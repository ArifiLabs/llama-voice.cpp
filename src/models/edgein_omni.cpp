#include "llama_voice/edgein_omni.hpp"
#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/text_normalizer.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#if defined(LLAMA_VOICE_USE_VULKAN) || defined(GGML_USE_VULKAN)
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(ctx, id);
    if (t == GGUF_TYPE_INT32)  return static_cast<uint32_t>(gguf_get_val_i32(ctx, id));
    return def_val;
}

float get_f32_kv(const gguf_context * ctx, const char * key, float def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def_val;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(ctx, id);
    return def_val;
}

std::string get_str_kv(const gguf_context * ctx, const char * key, const std::string & def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) return def_val;
    const char * s = gguf_get_val_str(ctx, id);
    return s ? std::string(s) : def_val;
}

std::vector<int32_t> get_i32_arr_kv(const gguf_context * ctx, const char * key, std::vector<int32_t> def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return def_val;
    if (gguf_get_arr_type(ctx, id) != GGUF_TYPE_INT32) return def_val;
    const size_t n = gguf_get_arr_n(ctx, id);
    const int32_t * ptr = static_cast<const int32_t *>(gguf_get_arr_data(ctx, id));
    if (!ptr || n == 0) return def_val;
    return std::vector<int32_t>(ptr, ptr + n);
}

std::vector<float> get_f32_arr_kv(const gguf_context * ctx, const char * key, std::vector<float> def_val) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return def_val;
    if (gguf_get_arr_type(ctx, id) != GGUF_TYPE_FLOAT32) return def_val;
    const size_t n = gguf_get_arr_n(ctx, id);
    const float * ptr = static_cast<const float *>(gguf_get_arr_data(ctx, id));
    if (!ptr || n == 0) return def_val;
    return std::vector<float>(ptr, ptr + n);
}

ggml_backend_t init_edgein_backend(const EdgeInLoadOptions & opts, bool & owns_backend, std::string & bname) {
    owns_backend = false;
    if (opts.shared_backend) {
        auto * b = static_cast<ggml_backend_t>(opts.shared_backend);
        bname = ggml_backend_name(b);
        return b;
    }
#if defined(LLAMA_VOICE_USE_VULKAN) || defined(GGML_USE_VULKAN)
    if (opts.use_vulkan && ggml_backend_vk_get_device_count() > 0) {
        const int dev = std::clamp(opts.gpu_device, 0, static_cast<int>(ggml_backend_vk_get_device_count()) - 1);
        ggml_backend_t vk = ggml_backend_vk_init(static_cast<size_t>(dev));
        if (vk) {
            owns_backend = true;
            bname = ggml_backend_name(vk);
            return vk;
        }
    }
#endif
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu) {
        ggml_backend_cpu_set_n_threads(cpu, std::max(1, opts.cpu_threads));
        owns_backend = true;
        bname = "CPU";
    }
    return cpu;
}

bool backend_is_gpu(ggml_backend_t b) {
    if (!b) return false;
    const char * nm = ggml_backend_name(b);
    return nm && std::strncmp(nm, "CPU", 3) != 0;
}

ggml_tensor * rms_norm_w(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * layer_norm_wb(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    ggml_tensor * y = ggml_mul(ctx, ggml_norm(ctx, x, eps), w);
    return b ? ggml_add(ctx, y, b) : y;
}

ggml_tensor * linear_opt_b(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = static_cast<float>(x->ne[0]);
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / n), 1.0f / std::sqrt(n));
}

// Host-side F32/F16/Q8_0 tensor read directly from a GGUF file stream.
std::vector<float> read_gguf_f32(std::ifstream & ifs, size_t data_off,
                                 const gguf_context * gctx, ggml_context * meta_ctx,
                                 const std::string & name) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) return {};
    ggml_tensor * meta = ggml_get_tensor(meta_ctx, name.c_str());
    if (!meta) return {};
    const size_t n_el = static_cast<size_t>(ggml_nelements(meta));
    const size_t sz   = gguf_get_tensor_size(gctx, tid);
    const size_t off  = data_off + gguf_get_tensor_offset(gctx, tid);
    std::vector<uint8_t> raw(sz);
    ifs.seekg(static_cast<std::streamoff>(off));
    ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(sz));
    std::vector<float> out(n_el, 0.0f);
    if (meta->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), n_el * sizeof(float));
    } else if (meta->type == GGML_TYPE_F16) {
        const auto * h = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (size_t i = 0; i < n_el; ++i) out[i] = ggml_fp16_to_fp32(h[i]);
    } else {
        const auto * tr = ggml_get_type_traits(meta->type);
        if (tr && tr->to_float) {
            tr->to_float(raw.data(), out.data(), static_cast<int64_t>(n_el));
        }
    }
    return out;
}

// Host-side F16 embedding table (used by Talker/ResidualPredictor codec history embeddings).
struct HostEmbF16 {
    int rows = 0;
    int dim  = 0;
    std::vector<ggml_fp16_t> data;

    void copy_row_to(int r, float * dst) const {
        if (r < 0 || r >= rows) { std::fill(dst, dst + dim, 0.0f); return; }
        const ggml_fp16_t * src = data.data() + static_cast<size_t>(r) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
    }
    void add_row_to(int r, float * dst) const {
        if (r < 0 || r >= rows) return;
        const ggml_fp16_t * src = data.data() + static_cast<size_t>(r) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) dst[i] += ggml_fp16_to_fp32(src[i]);
    }
};

// Host-side embedding table supporting ANY ggml quantization type (Q8_0, Q6_K, Q5_0, Q4_K, IQ4_*, F16, F32).
struct HostEmbQ8 {
    int rows = 0;
    int dim  = 0;
    ggml_type type = GGML_TYPE_Q8_0;
    size_t row_bytes = 0;
    std::vector<uint8_t> data;

    void lookup_f32(int r, float * dst) const {
        if (r < 0 || r >= rows) { std::fill(dst, dst + dim, 0.0f); return; }
        const uint8_t * ptr = data.data() + static_cast<size_t>(r) * row_bytes;
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, ptr, static_cast<size_t>(dim) * sizeof(float));
        } else if (type == GGML_TYPE_F16) {
            const auto * h = reinterpret_cast<const ggml_fp16_t *>(ptr);
            for (int i = 0; i < dim; ++i) dst[i] = ggml_fp16_to_fp32(h[i]);
        } else {
            const auto * tr = ggml_get_type_traits(type);
            if (tr && tr->to_float) {
                tr->to_float(ptr, dst, dim);
            } else {
                std::fill(dst, dst + dim, 0.0f);
            }
        }
    }
};

// Exact Slaney-scale 128-bin Whisper mel filterbank [128, 201].
std::vector<float> build_whisper_mel_filters(int n_mels = 128, int n_fft = 400, int sr = 16000) {
    const int n_freqs = n_fft / 2 + 1; // 201
    auto hz_to_mel = [](double hz) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        if (hz >= min_log_hz) return min_log_mel + std::log(hz / min_log_hz) / logstep;
        return hz / f_sp;
    };
    auto mel_to_hz = [](double mel) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        if (mel >= min_log_mel) return min_log_hz * std::exp(logstep * (mel - min_log_mel));
        return f_sp * mel;
    };

    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(static_cast<double>(sr) * 0.5);
    std::vector<double> f_pts(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        f_pts[static_cast<size_t>(i)] = mel_to_hz(m);
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
    for (int k = 0; k < n_freqs; ++k) {
        fft_freqs[static_cast<size_t>(k)] = static_cast<double>(k) * static_cast<double>(sr) / static_cast<double>(n_fft);
    }

    std::vector<float> filters(static_cast<size_t>(n_mels) * static_cast<size_t>(n_freqs), 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        const double fl = f_pts[static_cast<size_t>(m)];
        const double fc = f_pts[static_cast<size_t>(m + 1)];
        const double fr = f_pts[static_cast<size_t>(m + 2)];
        const double enorm = 2.0 / (fr - fl);
        for (int k = 0; k < n_freqs; ++k) {
            const double f = fft_freqs[static_cast<size_t>(k)];
            const double lower = (f - fl) / std::max(1e-12, fc - fl);
            const double upper = (fr - f) / std::max(1e-12, fr - fc);
            const double w = std::max(0.0, std::min(lower, upper)) * enorm;
            filters[static_cast<size_t>(m) * static_cast<size_t>(n_freqs) + static_cast<size_t>(k)] = static_cast<float>(w);
        }
    }
    return filters;
}

// Fast radix-2 FFT / Bluestein isn't needed for n_fft=400: precomputed DFT cos/sin table
// for 201 x 400 takes only 320 KB and runs 10 seconds of audio in < 4 ms on AVX2/AVX-512!
struct WhisperDft400 {
    static constexpr int kNfft   = 400;
    static constexpr int kNfreqs = 201;
    std::vector<float> hann;
    std::vector<float> cos_tbl; // [201, 400]
    std::vector<float> sin_tbl; // [201, 400]
    std::vector<float> mel_fb;  // [128, 201]

    WhisperDft400() {
        hann.resize(kNfft);
        for (int n = 0; n < kNfft; ++n) {
            hann[static_cast<size_t>(n)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / kNfft)));
        }
        cos_tbl.resize(static_cast<size_t>(kNfreqs) * kNfft);
        sin_tbl.resize(static_cast<size_t>(kNfreqs) * kNfft);
        for (int k = 0; k < kNfreqs; ++k) {
            for (int n = 0; n < kNfft; ++n) {
                const double ang = 2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kNfft);
                cos_tbl[static_cast<size_t>(k) * kNfft + static_cast<size_t>(n)] = static_cast<float>(std::cos(ang));
                sin_tbl[static_cast<size_t>(k) * kNfft + static_cast<size_t>(n)] = static_cast<float>(-std::sin(ang));
            }
        }
        mel_fb = build_whisper_mel_filters(128, kNfft, 16000);
    }
};

const WhisperDft400 & whisper_dft() {
    static const WhisperDft400 inst;
    return inst;
}

// SinusoidsPositionEmbedding matching Qwen3OmniMoeAudioEncoder [length, d_model]
std::vector<float> build_sinusoids_pos(int length, int d_model) {
    const int half = d_model / 2;
    const double log_inc = std::log(10000.0) / static_cast<double>(half - 1);
    std::vector<double> inv_t(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) inv_t[static_cast<size_t>(i)] = std::exp(-log_inc * static_cast<double>(i));
    std::vector<float> pos(static_cast<size_t>(length) * static_cast<size_t>(d_model));
    for (int t = 0; t < length; ++t) {
        float * row = pos.data() + static_cast<size_t>(t) * static_cast<size_t>(d_model);
        for (int i = 0; i < half; ++i) {
            const double ang = static_cast<double>(t) * inv_t[static_cast<size_t>(i)];
            row[i]        = static_cast<float>(std::sin(ang));
            row[half + i] = static_cast<float>(std::cos(ang));
        }
    }
    return pos;
}

void rms_normalize_inplace(float * v, int n, float eps = 1e-6f) {
    double s2 = 0.0;
    for (int i = 0; i < n; ++i) s2 += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(s2 / static_cast<double>(n) + static_cast<double>(eps)));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

inline float gelu_erf_f(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

bool needs_english_spoken_normalization(const std::string & s) {
    bool has_digit_or_sym = false;
    bool has_cjk = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c >= '0' && c <= '9') || c == '$' || c == '%' || c == '&' || c == '+') {
            has_digit_or_sym = true;
        }
        // UTF-8 CJK Unified Ideographs (U+4E00..U+9FFF => E4..E9 lead byte)
        if (c >= 0xE4 && c <= 0xE9 && i + 2 < s.size()) {
            has_cjk = true;
        }
    }
    return has_digit_or_sym && !has_cjk;
}

void linear_cpu(const float * x, const float * w, const float * b, float * y, int in_d, int out_d) {
    // 8-lane independent FMA accumulators (auto-vectorizes to AVX2 ymm / AVX-512 without -ffast-math)
    for (int o = 0; o < out_d; ++o) {
        const float * wrow = w + static_cast<size_t>(o) * static_cast<size_t>(in_d);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int i = 0;
        for (; i + 7 < in_d; i += 8) {
            for (int k = 0; k < 8; ++k) {
                acc[k] += wrow[i + k] * x[i + k];
            }
        }
        float sum = (b ? b[o] : 0.0f) + ((acc[0] + acc[1]) + (acc[2] + acc[3])) +
                    ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for (; i < in_d; ++i) sum += wrow[i] * x[i];
        y[o] = sum;
    }
}

int32_t sample_logits(const float * logits, int vocab, float temperature, int top_k, std::mt19937 & rng) {
    if (temperature <= 1e-5f || top_k == 1) {
        int best = 0;
        float bv = -INFINITY;
        for (int i = 0; i < vocab; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    const int k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
    std::vector<std::pair<float, int>> cand;
    cand.reserve(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        if (std::isfinite(logits[i])) cand.push_back({logits[i] / temperature, i});
    }
    if (cand.empty()) return 0;
    const int kk = std::min(k, static_cast<int>(cand.size()));
    std::nth_element(cand.begin(), cand.begin() + kk, cand.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(kk));
    float mx = -INFINITY;
    for (const auto & c : cand) mx = std::max(mx, c.first);
    std::vector<double> probs(static_cast<size_t>(kk));
    double sum = 0.0;
    for (int i = 0; i < kk; ++i) {
        probs[static_cast<size_t>(i)] = std::exp(static_cast<double>(cand[static_cast<size_t>(i)].first - mx));
        sum += probs[static_cast<size_t>(i)];
    }
    std::uniform_real_distribution<double> u(0.0, sum);
    double r = u(rng);
    for (int i = 0; i < kk; ++i) {
        r -= probs[static_cast<size_t>(i)];
        if (r <= 0.0) return cand[static_cast<size_t>(i)].second;
    }
    return cand[0].second;
}

// Device-accelerated 2-layer 256-dim StateHead (batched GEMM + FlashAttn on Vulkan/CPU backend)
struct DeviceStateHead {
    bool loaded = false;
    int  d_in = 2048, d = 256, n_layers = 2, n_heads = 4, n_out = 8, slots = 48;
    int  since_playing = 51;
    // Tiny host-side positional/flag embedding lookup tables (~60 KB total)
    std::vector<float> cls, pos, flag_w, since_w, since_bc_w;
    // Backend-resident weights inside tk_wctx (~8 MiB F32 / ~2.5 MiB Q5_0)
    ggml_tensor * inp_ln_w = nullptr, * inp_ln_b = nullptr;
    ggml_tensor * inp_lin_w = nullptr, * inp_lin_b = nullptr;
    ggml_tensor * out_ln_w = nullptr, * out_ln_b = nullptr;
    ggml_tensor * out_lin_w = nullptr, * out_lin_b = nullptr;
    struct Layer {
        ggml_tensor * norm1_w = nullptr, * norm1_b = nullptr;
        ggml_tensor * norm2_w = nullptr, * norm2_b = nullptr;
        ggml_tensor * qkv_w = nullptr, * qkv_b = nullptr;
        ggml_tensor * out_w = nullptr, * out_b = nullptr;
        ggml_tensor * fc1_w = nullptr, * fc1_b = nullptr;
        ggml_tensor * fc2_w = nullptr, * fc2_b = nullptr;
    };
    std::vector<Layer> layers;
};

// CPU-resident 2.28 MiB Calibrated DecisionHead (runs in ~50 us!)
struct HostDecisionHead {
    bool loaded = false;
    std::vector<int32_t> layers = {8, 10, 12};
    int projection = 24, hidden = 48, silence_cap = 80, playback_cap = 50;
    float minimum_answer = 0.548f;
    std::array<std::vector<float>, 6> proj_w, proj_b;
    std::vector<float> mixer0_w, mixer0_b, mixer2_w, mixer2_b;
    std::vector<float> temperature; // [2]

    EdgeInDecisionResult evaluate(const std::array<std::vector<float>, 3> & suffix_l,
                                  const std::array<std::vector<float>, 3> & last_audio_l,
                                  const std::array<std::vector<float>, 3> & first_audio_l,
                                  const EdgeInStateReading & acoustic,
                                  bool playing, int silence_frames, int since_play_frames) const {
        EdgeInDecisionResult res;
        if (!loaded) return res;
        const auto t0 = std::chrono::steady_clock::now();

        const int D = static_cast<int>(suffix_l[0].size()); // 2048
        std::vector<float> feat4096(static_cast<size_t>(2 * D));
        std::vector<float> mixer_in;
        mixer_in.reserve(static_cast<size_t>(6 * projection + 10));
        std::vector<float> proj_out(static_cast<size_t>(projection));

        // Exact flatten(1, 2) order: (suffix L8, L10, L12), then (last_audio L8, L10, L12)
        for (int pos_idx = 0; pos_idx < 2; ++pos_idx) {
            const auto & cand_arr = (pos_idx == 0) ? suffix_l : last_audio_l;
            for (int li = 0; li < 3; ++li) {
                const int tap_idx = pos_idx * 3 + li;
                const auto & c = cand_arr[static_cast<size_t>(li)];
                const auto & f = first_audio_l[static_cast<size_t>(li)];
                std::memcpy(feat4096.data(), c.data(), static_cast<size_t>(D) * sizeof(float));
                for (int i = 0; i < D; ++i) feat4096[static_cast<size_t>(D + i)] = c[static_cast<size_t>(i)] - f[static_cast<size_t>(i)];
                rms_normalize_inplace(feat4096.data(), D, 1e-6f);
                rms_normalize_inplace(feat4096.data() + D, D, 1e-6f);
                linear_cpu(feat4096.data(), proj_w[static_cast<size_t>(tap_idx)].data(),
                           proj_b[static_cast<size_t>(tap_idx)].data(), proj_out.data(), 2 * D, projection);
                mixer_in.insert(mixer_in.end(), proj_out.begin(), proj_out.end());
            }
        }
        // Append 8 acoustic values + log1p(min(sil, cap)) + min(since_play, cap)/cap
        for (int i = 0; i < 6; ++i) mixer_in.push_back(acoustic.probs[i]);
        mixer_in.push_back(acoustic.backchannel_prob);
        mixer_in.push_back(acoustic.english_prob);
        mixer_in.push_back(std::log1p(static_cast<float>(std::min(std::max(0, silence_frames), silence_cap))));
        mixer_in.push_back(static_cast<float>(std::min(std::max(0, since_play_frames), playback_cap)) /
                           static_cast<float>(std::max(1, playback_cap)));

        std::vector<float> h(static_cast<size_t>(hidden));
        linear_cpu(mixer_in.data(), mixer0_w.data(), mixer0_b.data(), h.data(), static_cast<int>(mixer_in.size()), hidden);
        for (float & v : h) v = gelu_erf_f(v);
        float logits6[6] = {};
        linear_cpu(h.data(), mixer2_w.data(), mixer2_b.data(), logits6, hidden, 6);

        const int mode = playing ? 1 : 0;
        const float temp = (temperature.size() >= 2 && temperature[static_cast<size_t>(mode)] > 1e-5f)
            ? temperature[static_cast<size_t>(mode)] : 1.0f;
        const float * row = logits6 + mode * 3;
        const float mx = std::max({row[0] / temp, row[1] / temp, row[2] / temp});
        float sum = 0.0f;
        for (int i = 0; i < 3; ++i) {
            res.probs[i] = std::exp(row[i] / temp - mx);
            sum += res.probs[i];
        }
        for (int i = 0; i < 3; ++i) res.probs[i] /= std::max(1e-12f, sum);

        int idx = 0;
        if (res.probs[1] > res.probs[idx]) idx = 1;
        if (res.probs[2] > res.probs[idx]) idx = 2;
        if (!playing && idx == 0 && res.probs[0] < minimum_answer) idx = 1;

        static constexpr const char * kActions[2][3] = {
            {"answer", "listen", "ignore"},
            {"yield",  "continue", "ignore"}
        };
        res.action  = kActions[mode][idx];
        res.head_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
};

} // namespace

// =============================================================================
// EdgeInOmniModel::Impl
// =============================================================================

struct EdgeInOmniModel::Impl {
    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    bool                  is_gpu        = false;
    std::string           bname         = "none";
    mutable ggml_gallocr_t own_allocr    = nullptr;
    ggml_gallocr_t         shared_allocr = nullptr;
    size_t                total_wbytes  = 0;

    BpeTokenizer          tokenizer;
    std::string           qa_prompt    = "Listen to the user's speech and answer.";
    std::string           reply_prompt = "You are a helpful real-time voice assistant. Keep replies concise and natural.";

    // --- 1. Thinker (Qwen3.5-2B) ---
    int   lm_layers     = 24;
    int   lm_hidden     = 2048;
    int   lm_inter      = 6144;
    int   lm_vocab      = 248320;
    int   lm_heads      = 8;
    int   lm_kv_heads   = 2;
    int   lm_head_dim   = 256;
    int   lm_full_int   = 4;
    int   lm_conv_k     = 4;
    int   lm_lin_kh     = 16;
    int   lm_lin_vh     = 16;
    int   lm_lin_kd     = 128;
    int   lm_lin_vd     = 128;
    float lm_eps        = 1e-6f;
    float lm_rope_theta = 10000000.0f;
    float lm_rot_frac   = 0.25f;
    int   max_seq_len   = 2048;
    int32_t audio_pad_id = 248076;
    std::array<int32_t, 3> audio_special_ids = {248070, 248071, 248076};

    ggml_context *        lm_wctx = nullptr;
    ggml_backend_buffer_t lm_wbuf = nullptr;
    ggml_tensor *         lm_embed_w = nullptr;
    ggml_tensor *         lm_norm_w  = nullptr;
    HostEmbQ8             lm_embed_host;
    std::vector<float>    audio_special_host; // [3, 2048]

    struct LmLayerW {
        bool is_full_attn = false;
        ggml_tensor * ln1_w = nullptr, * ln2_w = nullptr;
        ggml_tensor * gate_w = nullptr, * up_w = nullptr, * down_w = nullptr;
        // Linear attention (Gated DeltaNet)
        ggml_tensor * qkv_w = nullptr, * z_w = nullptr, * a_w = nullptr, * b_w = nullptr;
        ggml_tensor * conv_w = nullptr, * dt_b = nullptr, * neg_a = nullptr, * gdn_norm_w = nullptr, * out_w = nullptr;
        // Full attention (GQA + Q gate)
        ggml_tensor * q_w = nullptr, * k_w = nullptr, * v_w = nullptr, * o_w = nullptr;
        ggml_tensor * q_norm_w = nullptr, * k_norm_w = nullptr;
    };
    std::vector<LmLayerW> lm_ly;

    // Persistent Thinker recurrent + KV state (ping-pong for GDN conv/SSM states -> zero aliasing!)
    struct ThinkerState {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        std::array<std::vector<ggml_tensor *>, 2> conv_s; // 2 x 18 x [3, 6144] F32
        std::array<std::vector<ggml_tensor *>, 2> ssm_s;  // 2 x 18 x [128, 128, 16] F32
        std::vector<ggml_tensor *>                k_cache; // 6 x [256, max_seq, 2] F16
        std::vector<ggml_tensor *>                v_cache; // 6 x [256, max_seq, 2] F16
        int cur_slot = 0;
        int seq_pos  = 0;

        void free_all() {
            if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            conv_s[0].clear(); conv_s[1].clear();
            ssm_s[0].clear();  ssm_s[1].clear();
            k_cache.clear();   v_cache.clear();
            cur_slot = 0;
            seq_pos  = 0;
        }
        void reset() {
            if (buf) ggml_backend_buffer_clear(buf, 0);
            cur_slot = 0;
            seq_pos  = 0;
        }
    };
    mutable ThinkerState lm_state;
    mutable ThinkerState lm_state8; // Dedicated stateless-reset scratch for 8-layer StateHead ticks

    // --- 2. Audio Encoder (24L Qwen3OmniMoeAudioEncoder + align MLP) ---
    bool aud_loaded = false;
    int  aud_layers = 24, aud_d_model = 1024, aud_heads = 16, aud_ffn = 4096, aud_n_window = 50, aud_n_window_infer = 800;
    float align_out_scale = 1.0f;
    ggml_context *        aud_wctx = nullptr;
    ggml_backend_buffer_t aud_wbuf = nullptr;
    ggml_tensor * aud_conv1_w = nullptr, * aud_conv1_b = nullptr;
    ggml_tensor * aud_conv2_w = nullptr, * aud_conv2_b = nullptr;
    ggml_tensor * aud_conv3_w = nullptr, * aud_conv3_b = nullptr;
    ggml_tensor * aud_conv_out_w = nullptr;
    ggml_tensor * aud_pos_emb    = nullptr; // [1024, 1500] F32
    ggml_tensor * aud_ln_post_w = nullptr, * aud_ln_post_b = nullptr;
    ggml_tensor * aud_proj1_w = nullptr, * aud_proj1_b = nullptr;
    ggml_tensor * aud_proj2_w = nullptr, * aud_proj2_b = nullptr;
    ggml_tensor * align_norm_w = nullptr, * align_norm_b = nullptr;
    ggml_tensor * align_proj_w = nullptr, * align_proj_b = nullptr;
    ggml_tensor * align_proj2_w = nullptr, * align_proj2_b = nullptr;
    struct AudLayerW {
        ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr, * ln2_w = nullptr, * ln2_b = nullptr;
        ggml_tensor * q_w = nullptr, * q_b = nullptr, * k_w = nullptr, * k_b = nullptr;
        ggml_tensor * v_w = nullptr, * v_b = nullptr, * o_w = nullptr, * o_b = nullptr;
        ggml_tensor * fc1_w = nullptr, * fc1_b = nullptr, * fc2_w = nullptr, * fc2_b = nullptr;
    };
    std::vector<AudLayerW> aud_ly;

    // --- 3. Duplex Heads (Backend-accelerated StateHead + CPU DecisionHead) ---
    DeviceStateHead  state_head;
    HostDecisionHead decision_head;

    // --- 4. Talker (12L Qwen3) + 5-Group ResidualPredictor (2L Qwen3) ---
    bool tk_loaded = false;
    int  tk_layers = 12, tk_hidden = 1024, tk_inter = 3072, tk_heads = 16, tk_kv_heads = 8, tk_head_dim = 128;
    int  tk_cb_size = 2048, tk_num_groups = 16, tk_feat_w = 6144;
    int  rp_layers = 2, rp_inter = 1664, rp_top_k = 50, tk_top_k = 50;
    float tk_eps = 1e-6f, tk_rope_theta = 1000000.0f, tk_temp = 0.9f, tk_rep_pen = 1.05f;
    std::vector<float> rp_group_temps = {0.3f, 0.3f, 0.3f, 0.2f, 0.2f};
    static constexpr int kMaxTkSeq = 1600;
    static constexpr int kMaxRpSeq = 8;

    ggml_context *        tk_wctx = nullptr;
    ggml_backend_buffer_t tk_wbuf = nullptr;
    ggml_context *        tk_kvctx = nullptr;
    ggml_backend_buffer_t tk_kvbuf = nullptr;
    struct Qwen3LayerW {
        ggml_tensor * ln1_w = nullptr, * ln2_w = nullptr;
        ggml_tensor * q_norm_w = nullptr, * k_norm_w = nullptr;
        ggml_tensor * q_w = nullptr, * k_w = nullptr, * v_w = nullptr, * o_w = nullptr;
        ggml_tensor * gate_w = nullptr, * up_w = nullptr, * down_w = nullptr;
    };
    std::vector<Qwen3LayerW>   tk_ly, rp_ly;
    ggml_tensor *              tk_norm_w = nullptr, * rp_norm_w = nullptr;
    ggml_tensor *              tk_q0_head_w = nullptr;
    std::vector<ggml_tensor *> rp_head_w; // 15 x [1024, 2048]
    std::vector<ggml_tensor *> tk_k_cache, tk_v_cache;
    std::vector<ggml_tensor *> rp_k_cache, rp_v_cache;

    // Host-side Talker helper tensors (tiny, instant CPU arithmetic)
    std::vector<float>        tk_text_proj_w, tk_text_proj_b; // [1024, 6144] + [1024]
    std::vector<float>        tk_eos_head_w;                  // [1024]
    std::vector<float>        tk_read_head_w, tk_read_head_b; // [1024] + [1]
    std::vector<float>        tk_codec_bos;                   // [1024]
    std::vector<float>        tk_prefix;                      // [9 * 1024]
    std::vector<float>        tk_tts_eos, tk_tts_pad;         // [1024]
    std::array<HostEmbF16, 16> tk_cb_embs;                    // 16 x [2048, 1024] F16

    // --- 5. Shared Stateful 12.5 Hz Codec Decoder ---
    Qwen3TtsDecoder12Hz                               decoder;
    mutable std::unique_ptr<Qwen3TtsDecoder12Hz::StreamState> dec_stream;

    mutable std::mutex mu;

    ~Impl() { reset(); }

    void reset() {
        dec_stream.reset();
        decoder.unload();
        lm_state.free_all();
        lm_state8.free_all();
        if (tk_kvbuf) { ggml_backend_buffer_free(tk_kvbuf); tk_kvbuf = nullptr; }
        if (tk_kvctx) { ggml_free(tk_kvctx); tk_kvctx = nullptr; }
        if (tk_wbuf)  { ggml_backend_buffer_free(tk_wbuf); tk_wbuf = nullptr; }
        if (tk_wctx)  { ggml_free(tk_wctx); tk_wctx = nullptr; }
        if (aud_wbuf) { ggml_backend_buffer_free(aud_wbuf); aud_wbuf = nullptr; }
        if (aud_wctx) { ggml_free(aud_wctx); aud_wctx = nullptr; }
        if (lm_wbuf)  { ggml_backend_buffer_free(lm_wbuf); lm_wbuf = nullptr; }
        if (lm_wctx)  { ggml_free(lm_wctx); lm_wctx = nullptr; }
        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (backend && owns_backend) ggml_backend_free(backend);
        backend = nullptr;
        owns_backend = false;
        is_gpu = false;
        bname = "none";
        total_wbytes = 0;
        aud_loaded = false;
        tk_loaded = false;
        state_head.loaded = false;
        decision_head.loaded = false;
        lm_ly.clear(); aud_ly.clear(); tk_ly.clear(); rp_ly.clear(); rp_head_w.clear();
        tk_k_cache.clear(); tk_v_cache.clear(); rp_k_cache.clear(); rp_v_cache.clear();
    }

    ggml_gallocr_t get_allocr() const {
        if (shared_allocr) return shared_allocr;
        if (!own_allocr) own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return own_allocr;
    }

    bool alloc_thinker_state(ThinkerState & st, int n_layers_alloc, int kv_cap) const {
        st.free_all();
        int n_lin = 0, n_full = 0;
        for (int l = 0; l < n_layers_alloc; ++l) {
            if (lm_ly[static_cast<size_t>(l)].is_full_attn) ++n_full; else ++n_lin;
        }
        const size_t nt = static_cast<size_t>(n_lin) * 4u + static_cast<size_t>(n_full) * 2u + 8u;
        st.ctx = ggml_init({ggml_tensor_overhead() * nt, nullptr, true});
        if (!st.ctx) return false;
        const int64_t qkv_ch = static_cast<int64_t>(lm_lin_kh * lm_lin_kd * 2 + lm_lin_vh * lm_lin_vd);
        for (int s = 0; s < 2; ++s) {
            st.conv_s[static_cast<size_t>(s)].resize(static_cast<size_t>(n_lin));
            st.ssm_s[static_cast<size_t>(s)].resize(static_cast<size_t>(n_lin));
            for (int i = 0; i < n_lin; ++i) {
                st.conv_s[static_cast<size_t>(s)][static_cast<size_t>(i)] =
                    ggml_new_tensor_2d(st.ctx, GGML_TYPE_F32, lm_conv_k - 1, qkv_ch);
                st.ssm_s[static_cast<size_t>(s)][static_cast<size_t>(i)] =
                    ggml_new_tensor_3d(st.ctx, GGML_TYPE_F32, lm_lin_vd, lm_lin_vd, lm_lin_vh);
            }
        }
        st.k_cache.resize(static_cast<size_t>(n_full));
        st.v_cache.resize(static_cast<size_t>(n_full));
        for (int i = 0; i < n_full; ++i) {
            st.k_cache[static_cast<size_t>(i)] = ggml_new_tensor_3d(st.ctx, GGML_TYPE_F16, lm_head_dim, kv_cap, lm_kv_heads);
            st.v_cache[static_cast<size_t>(i)] = ggml_new_tensor_3d(st.ctx, GGML_TYPE_F16, lm_head_dim, kv_cap, lm_kv_heads);
        }
        st.buf = ggml_backend_alloc_ctx_tensors(st.ctx, backend);
        if (!st.buf) { st.free_all(); return false; }
        st.reset();
        return true;
    }

    // Lookup token embeddings on CPU and add learned audio_special offsets for <|audio_start|>/<|audio_end|>/<|audio_pad|>
    std::vector<float> embed_tokens_host(const std::vector<int32_t> & ids) const {
        std::vector<float> emb(ids.size() * static_cast<size_t>(lm_hidden));
        for (size_t t = 0; t < ids.size(); ++t) {
            float * dst = emb.data() + t * static_cast<size_t>(lm_hidden);
            lm_embed_host.lookup_f32(ids[t], dst);
            if (audio_special_host.size() >= static_cast<size_t>(3 * lm_hidden)) {
                for (int s = 0; s < 3; ++s) {
                    if (ids[t] == audio_special_ids[static_cast<size_t>(s)]) {
                        const float * sp = audio_special_host.data() + static_cast<size_t>(s * lm_hidden);
                        for (int i = 0; i < lm_hidden; ++i) dst[i] += sp[i];
                    }
                }
            }
        }
        return emb;
    }

    // Encode mel [128, n_mel_frames] through AudioEncoder + align MLP.
    // For general speech: chunk_frames=100 (13 tokens/chunk, window_tokens=104).
    // For 3.84s StateHead window: chunk_frames=48 (6 tokens/chunk, window_tokens=48).
    std::vector<float> run_audio_encoder_locked(const float * mel_128xF, int n_mel_frames,
                                                int chunk_frames, int window_tokens,
                                                int & out_tokens) const {
        out_tokens = 0;
        if (!aud_loaded || n_mel_frames <= 0) return {};

        const int n_chunks = (n_mel_frames + chunk_frames - 1) / chunk_frames;
        const int padded_f = n_chunks * chunk_frames;
        // Pack [chunk_frames, 128, 1, n_chunks] F32 (contiguous chunk-major, time innermost)
        std::vector<float> inp_buf(static_cast<size_t>(n_chunks) * 128u * static_cast<size_t>(chunk_frames), 0.0f);
        for (int c = 0; c < n_chunks; ++c) {
            for (int m = 0; m < 128; ++m) {
                float * dst = inp_buf.data() + (static_cast<size_t>(c) * 128u + static_cast<size_t>(m)) * static_cast<size_t>(chunk_frames);
                const float * src = mel_128xF + static_cast<size_t>(m) * static_cast<size_t>(n_mel_frames);
                const int f0 = c * chunk_frames;
                const int copy_n = std::max(0, std::min(chunk_frames, n_mel_frames - f0));
                if (copy_n > 0) std::memcpy(dst, src + f0, static_cast<size_t>(copy_n) * sizeof(float));
            }
        }
        (void) padded_f;

        const int tok_per_chunk = ((chunk_frames + 1) / 2 + 1) / 2;
        const int tok_per_chunk3 = (tok_per_chunk + 1) / 2; // 100->13, 48->6
        const int n_pos_total = n_chunks * tok_per_chunk3;
        const int n_out = (chunk_frames == 100)
            ? mel_token_count(n_mel_frames)
            : n_pos_total;

        const size_t max_nodes = 4096u;
        ggml_context * gctx = ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
        if (!gctx) return {};
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * t_inp  = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, chunk_frames, 128, 1, n_chunks);
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_out, n_out);
        ggml_set_input(t_inp);
        ggml_set_input(t_mask);

        auto conv_blk = [&](ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
            x = ggml_conv_2d(gctx, w, x, 2, 2, 1, 1, 1, 1);
            x = ggml_add(gctx, x, ggml_reshape_4d(gctx, b, 1, 1, x->ne[2], 1));
            return ggml_gelu_erf(gctx, x);
        };
        ggml_tensor * cur = conv_blk(t_inp, aud_conv1_w, aud_conv1_b);
        cur = conv_blk(cur, aud_conv2_w, aud_conv2_b);
        cur = conv_blk(cur, aud_conv3_w, aud_conv3_b); // [OW=tok_per_chunk3, OH=16, OC=480, n_chunks]

        // Permute [OW, OH, OC, n_chunks] -> [OH, OC, OW, n_chunks] -> [OH*OC=7680, OW*n_chunks]
        cur = ggml_cont(gctx, ggml_permute(gctx, cur, 2, 0, 1, 3));
        cur = ggml_reshape_2d(gctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        cur = ggml_mul_mat(gctx, aud_conv_out_w, cur); // [1024, n_pos_total]

        // Per-chunk sinusoidal positional embedding repeat pos[0..tok_per_chunk3-1]
        ggml_tensor * pos_slice = ggml_view_2d(gctx, aud_pos_emb, aud_d_model, tok_per_chunk3, aud_pos_emb->nb[1], 0);
        ggml_tensor * pos_rep   = ggml_repeat(gctx, pos_slice, ggml_new_tensor_2d(gctx, GGML_TYPE_F32, aud_d_model, n_pos_total));
        cur = ggml_add(gctx, cur, pos_rep);
        if (n_out < n_pos_total) {
            cur = ggml_cont(gctx, ggml_view_2d(gctx, cur, aud_d_model, n_out, cur->nb[1], 0));
        }

        const int hd = aud_d_model / aud_heads; // 64
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int l = 0; l < aud_layers; ++l) {
            const auto & ly = aud_ly[static_cast<size_t>(l)];
            ggml_tensor * xn = layer_norm_wb(gctx, cur, ly.ln1_w, ly.ln1_b, 1e-5f);
            ggml_tensor * q  = ggml_permute(gctx, ggml_reshape_3d(gctx, linear_opt_b(gctx, xn, ly.q_w, ly.q_b), hd, aud_heads, n_out), 0, 2, 1, 3);
            ggml_tensor * k  = ggml_cpy(gctx, ggml_permute(gctx, ggml_reshape_3d(gctx, linear_opt_b(gctx, xn, ly.k_w, ly.k_b), hd, aud_heads, n_out), 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, n_out, aud_heads));
            ggml_tensor * v  = ggml_cpy(gctx, ggml_permute(gctx, ggml_reshape_3d(gctx, linear_opt_b(gctx, xn, ly.v_w, ly.v_b), hd, aud_heads, n_out), 0, 2, 1, 3),
                                        ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, n_out, aud_heads));
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, q, k, v, t_mask, attn_scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), aud_d_model, n_out);
            cur = ggml_add(gctx, cur, linear_opt_b(gctx, ao, ly.o_w, ly.o_b));

            ggml_tensor * rn = layer_norm_wb(gctx, cur, ly.ln2_w, ly.ln2_b, 1e-5f);
            ggml_tensor * ff = linear_opt_b(gctx, ggml_gelu_erf(gctx, linear_opt_b(gctx, rn, ly.fc1_w, ly.fc1_b)), ly.fc2_w, ly.fc2_b);
            cur = ggml_add(gctx, cur, ff);
        }

        cur = layer_norm_wb(gctx, cur, aud_ln_post_w, aud_ln_post_b, 1e-5f);
        cur = ggml_gelu_erf(gctx, linear_opt_b(gctx, cur, aud_proj1_w, aud_proj1_b));
        cur = linear_opt_b(gctx, cur, aud_proj2_w, aud_proj2_b); // [2048, n_out]

        // AudioProjector align: LN(2048) -> proj(16384) -> GELU -> proj2(2048) * out_scale
        cur = layer_norm_wb(gctx, cur, align_norm_w, align_norm_b, 1e-5f);
        cur = ggml_gelu_erf(gctx, linear_opt_b(gctx, cur, align_proj_w, align_proj_b));
        cur = linear_opt_b(gctx, cur, align_proj2_w, align_proj2_b);
        cur = ggml_scale(gctx, cur, align_out_scale);
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        auto * allocr = get_allocr();
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(gctx); return {}; }

        ggml_backend_tensor_set(t_inp, inp_buf.data(), 0, inp_buf.size() * sizeof(float));
        std::vector<ggml_fp16_t> mask(static_cast<size_t>(n_out) * static_cast<size_t>(n_out));
        const ggml_fp16_t f0 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t fi = ggml_fp32_to_fp16(-INFINITY);
        const int win = std::max(1, window_tokens);
        for (int i = 0; i < n_out; ++i) {
            const int wi = i / win;
            for (int j = 0; j < n_out; ++j) {
                mask[static_cast<size_t>(i) * static_cast<size_t>(n_out) + static_cast<size_t>(j)] =
                    ((j / win) == wi) ? f0 : fi;
            }
        }
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(gctx); return {}; }
        std::vector<float> out(static_cast<size_t>(n_out) * static_cast<size_t>(lm_hidden));
        ggml_backend_tensor_get(cur, out.data(), 0, out.size() * sizeof(float));
        ggml_free(gctx);
        out_tokens = n_out;
        return out;
    }

    // Run 2-layer 256-dim StateHead on backend (batched GEMM + FlashAttn, ~1-2 ms!)
    void run_state_head_locked(const float * feats_48x2048, bool playing, int since_stop, int since_bc,
                               EdgeInStateReading & out) const {
        const auto & sh = state_head;
        if (!sh.loaded || !backend) return;
        const int slots = sh.slots; // 48
        const int S     = slots + 1; // 49
        const int D     = sh.d;      // 256
        const int H     = sh.n_heads; // 4
        const int hd    = D / H;     // 64

        const int fl = playing ? 1 : 0;
        const int sn = std::clamp(playing ? sh.since_playing : since_stop, 0, sh.since_playing);
        const int sb = std::clamp(since_bc, 0, 50);
        const float * frow = sh.flag_w.data() + static_cast<size_t>(fl) * static_cast<size_t>(D);
        const float * srow = sh.since_w.data() + static_cast<size_t>(sn) * static_cast<size_t>(D);
        const float * brow = sh.since_bc_w.empty() ? nullptr : (sh.since_bc_w.data() + static_cast<size_t>(sb) * static_cast<size_t>(D));

        std::vector<float> cls_init(static_cast<size_t>(D));
        std::vector<float> pos48(static_cast<size_t>(slots) * static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
            cls_init[static_cast<size_t>(i)] = sh.cls[static_cast<size_t>(i)] + sh.pos[static_cast<size_t>(i)] +
                                               frow[i] + srow[i] + (brow ? brow[i] : 0.0f);
        }
        for (int t = 0; t < slots; ++t) {
            float * dst = pos48.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
            const float * prow = sh.pos.data() + static_cast<size_t>(t + 1) * static_cast<size_t>(D);
            for (int i = 0; i < D; ++i) {
                dst[i] = prow[i] + frow[i] + srow[i] + (brow ? brow[i] : 0.0f);
            }
        }

        const size_t max_nodes = 512u;
        ggml_context * gctx = ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
        if (!gctx) return;
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * t_feats = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, sh.d_in, slots);
        ggml_tensor * t_cls   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, 1);
        ggml_tensor * t_pos48 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, slots);
        ggml_set_input(t_feats);
        ggml_set_input(t_cls);
        ggml_set_input(t_pos48);

        ggml_tensor * x48 = linear_opt_b(gctx, layer_norm_wb(gctx, t_feats, sh.inp_ln_w, sh.inp_ln_b, 1e-5f),
                                         sh.inp_lin_w, sh.inp_lin_b);
        x48 = ggml_add(gctx, x48, t_pos48);
        ggml_tensor * x = ggml_concat(gctx, t_cls, x48, 1); // [256, 49]

        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int l = 0; l < sh.n_layers; ++l) {
            const auto & ly = sh.layers[static_cast<size_t>(l)];
            ggml_tensor * xn  = layer_norm_wb(gctx, x, ly.norm1_w, ly.norm1_b, 1e-5f);
            ggml_tensor * qkv = linear_opt_b(gctx, xn, ly.qkv_w, ly.qkv_b); // [768, 49]

            auto slice_h = [&](size_t off_f) {
                ggml_tensor * v = ggml_cont(gctx, ggml_view_2d(gctx, qkv, D, S, qkv->nb[1], off_f * sizeof(float)));
                return ggml_permute(gctx, ggml_reshape_3d(gctx, v, hd, H, S), 0, 2, 1, 3); // [hd, S, H]
            };
            ggml_tensor * q = slice_h(0);
            ggml_tensor * k = ggml_cpy(gctx, slice_h(static_cast<size_t>(D)), ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, S, H));
            ggml_tensor * v = ggml_cpy(gctx, slice_h(static_cast<size_t>(2 * D)), ggml_new_tensor_3d(gctx, GGML_TYPE_F16, hd, S, H));
            ggml_tensor * ao = ggml_flash_attn_ext(gctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), D, S);
            x = ggml_add(gctx, x, linear_opt_b(gctx, ao, ly.out_w, ly.out_b));

            ggml_tensor * rn = layer_norm_wb(gctx, x, ly.norm2_w, ly.norm2_b, 1e-5f);
            ggml_tensor * ff = linear_opt_b(gctx, ggml_gelu_erf(gctx, linear_opt_b(gctx, rn, ly.fc1_w, ly.fc1_b)),
                                            ly.fc2_w, ly.fc2_b);
            x = ggml_add(gctx, x, ff);
        }

        ggml_tensor * cls_out = ggml_cont(gctx, ggml_view_2d(gctx, x, D, 1, x->nb[1], 0));
        ggml_tensor * logits_t = linear_opt_b(gctx, layer_norm_wb(gctx, cls_out, sh.out_ln_w, sh.out_ln_b, 1e-5f),
                                              sh.out_lin_w, sh.out_lin_b);
        ggml_set_output(logits_t);
        ggml_build_forward_expand(gf, logits_t);

        auto * allocr = get_allocr();
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(gctx); return; }
        ggml_backend_tensor_set(t_feats, feats_48x2048, 0, static_cast<size_t>(slots * sh.d_in) * sizeof(float));
        ggml_backend_tensor_set(t_cls, cls_init.data(), 0, cls_init.size() * sizeof(float));
        ggml_backend_tensor_set(t_pos48, pos48.data(), 0, pos48.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(gctx); return; }

        std::vector<float> logits(static_cast<size_t>(sh.n_out), 0.0f);
        ggml_backend_tensor_get(logits_t, logits.data(), 0, logits.size() * sizeof(float));
        ggml_free(gctx);

        float mx = -INFINITY;
        for (int i = 0; i < 6; ++i) mx = std::max(mx, logits[static_cast<size_t>(i)]);
        float sum = 0.0f;
        for (int i = 0; i < 6; ++i) {
            out.probs[i] = std::exp(logits[static_cast<size_t>(i)] - mx);
            sum += out.probs[i];
        }
        int best = 0;
        for (int i = 0; i < 6; ++i) {
            out.probs[i] /= std::max(1e-12f, sum);
            if (out.probs[i] > out.probs[best]) best = i;
        }
        out.top_state = best;
        if (sh.n_out >= 8) {
            out.backchannel_prob = sigmoid_f(logits[6]);
            out.english_prob     = sigmoid_f(logits[7]);
        }
    }

    // Single-pass batched Thinker feature extraction for normalized spoken reply text
    // (keeps displayed text exact like "21 degrees" while giving Talker "twenty-one degrees").
    bool extract_spoken_features_locked(const std::vector<float> & prompt_embeds,
                                        int                        prompt_len,
                                        const std::string &        spoken_text,
                                        std::vector<float> &       out_feats) const {
        auto sp_ids = tokenizer.encode(spoken_text);
        if (sp_ids.empty()) return false;
        const int sp_len = static_cast<int>(sp_ids.size());
        if (prompt_len + sp_len > max_seq_len) return false;

        auto sp_emb = embed_tokens_host(sp_ids);
        std::vector<float> full_emb;
        full_emb.reserve(prompt_embeds.size() + sp_emb.size());
        full_emb.insert(full_emb.end(), prompt_embeds.begin(), prompt_embeds.end());
        full_emb.insert(full_emb.end(), sp_emb.begin(), sp_emb.end());

        lm_state.reset();
        std::vector<float> h0, h16, h24;
        ThinkerTaps taps;
        taps.all_positions = true;
        taps.h0 = &h0; taps.h16 = &h16; taps.h24 = &h24;
        if (!run_thinker_step_locked(lm_state, full_emb.data(), prompt_len + sp_len,
                                     lm_layers, false, nullptr, &taps)) {
            return false;
        }
        const size_t D = static_cast<size_t>(lm_hidden);
        if (h0.size() < static_cast<size_t>(prompt_len + sp_len) * D ||
            h16.size() < static_cast<size_t>(prompt_len + sp_len) * D ||
            h24.size() < static_cast<size_t>(prompt_len + sp_len) * D) {
            return false;
        }
        out_feats.clear();
        out_feats.reserve(static_cast<size_t>(sp_len) * 3u * D);
        std::vector<float> v0(D), v16(D), v24(D);
        for (int t = 0; t < sp_len; ++t) {
            const size_t off = static_cast<size_t>(prompt_len + t) * D;
            std::memcpy(v0.data(),  h0.data()  + off, D * sizeof(float));
            std::memcpy(v16.data(), h16.data() + off, D * sizeof(float));
            std::memcpy(v24.data(), h24.data() + off, D * sizeof(float));
            rms_normalize_inplace(v0.data(),  lm_hidden, 1e-6f);
            rms_normalize_inplace(v16.data(), lm_hidden, 1e-6f);
            rms_normalize_inplace(v24.data(), lm_hidden, 1e-6f);
            out_feats.insert(out_feats.end(), v0.begin(),  v0.end());
            out_feats.insert(out_feats.end(), v16.begin(), v16.end());
            out_feats.insert(out_feats.end(), v24.begin(), v24.end());
        }
        return !out_feats.empty();
    }

    // Run Thinker (Qwen3.5-2B) on `embeds [T * 2048]` advancing `st`.
    // - `depth`: 8 for early-exit StateHead, 24 for full generation.
    // - `want_logits`: compute tied lm_head logits on the last token.
    // - `taps`: optional pointers to collect full [T * 2048] or last [2048] hidden taps.
    struct ThinkerTaps {
        bool all_positions = false;
        std::vector<float> * h0  = nullptr;
        std::vector<float> * h8  = nullptr;
        std::vector<float> * h10 = nullptr;
        std::vector<float> * h12 = nullptr;
        std::vector<float> * h16 = nullptr;
        std::vector<float> * h24 = nullptr; // post lm.norm (at depth)
    };

    bool run_thinker_step_locked(ThinkerState & st, const float * embeds, int T, int depth,
                                 bool want_logits, std::vector<float> * logits_out,
                                 ThinkerTaps * taps = nullptr) const {
        if (!lm_wbuf || !st.buf || T <= 0 || depth <= 0 || depth > lm_layers) return false;
        if (st.seq_pos + T > max_seq_len && depth > 8) return false;

        const size_t max_nodes = 4096u;
        ggml_context * gctx = ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
        if (!gctx) return false;
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * t_emb  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, lm_hidden, T);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        const int kv_len     = st.seq_pos + T;
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kv_len, T);
        ggml_set_input(t_emb);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);

        const int s_in_idx  = st.cur_slot;
        const int s_out_idx = 1 - st.cur_slot;
        const int n_rot     = std::max(2, static_cast<int>(std::lround(static_cast<double>(lm_head_dim) * lm_rot_frac)));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(lm_head_dim));
        const int64_t qkv_ch = static_cast<int64_t>(lm_lin_kh * lm_lin_kd * 2 + lm_lin_vh * lm_lin_vd);

        ggml_tensor * cur = t_emb;
        ggml_tensor * tap8 = nullptr, * tap10 = nullptr, * tap12 = nullptr, * tap16 = nullptr;
        auto select_tap = [&](ggml_tensor * x) -> ggml_tensor * {
            if (!taps || taps->all_positions || T == 1) return x;
            return ggml_cont(gctx, ggml_view_2d(gctx, x, lm_hidden, 1, x->nb[1],
                                                static_cast<size_t>(T - 1) * x->nb[1]));
        };

        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < depth; ++l) {
            const auto & ly = lm_ly[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, cur, ly.ln1_w, lm_eps);
            ggml_tensor * attn_out = nullptr;

            if (!ly.is_full_attn) {
                ggml_tensor * qkv = ggml_mul_mat(gctx, ly.qkv_w, xn); // [6144, T]
                ggml_tensor * z   = ggml_mul_mat(gctx, ly.z_w,   xn); // [2048, T]
                ggml_tensor * a   = ggml_mul_mat(gctx, ly.a_w,   xn); // [16, T]
                ggml_tensor * b   = ggml_mul_mat(gctx, ly.b_w,   xn); // [16, T]

                ggml_tensor * beta = ggml_reshape_4d(gctx, ggml_sigmoid(gctx, b), 1, lm_lin_vh, T, 1);
                ggml_tensor * gate = ggml_mul(gctx, ggml_softplus(gctx, ggml_add(gctx, a, ly.dt_b)), ly.neg_a);
                gate = ggml_reshape_4d(gctx, gate, 1, lm_lin_vh, T, 1);

                // Causal SSM conv1d state [3, 6144] -> concat with transpose(qkv) [T, 6144]
                ggml_tensor * cs_in  = st.conv_s[static_cast<size_t>(s_in_idx)][static_cast<size_t>(lin_idx)];
                ggml_tensor * cs_out = st.conv_s[static_cast<size_t>(s_out_idx)][static_cast<size_t>(lin_idx)];
                ggml_tensor * c_in   = ggml_concat(gctx, cs_in, ggml_cont(gctx, ggml_transpose(gctx, qkv)), 0); // [3+T, 6144]
                ggml_tensor * c_next = ggml_view_2d(gctx, c_in, lm_conv_k - 1, qkv_ch, c_in->nb[1],
                                                    static_cast<size_t>(T) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, c_next, cs_out));

                ggml_tensor * c_out = ggml_silu(gctx, ggml_ssm_conv(gctx, c_in, ly.conv_w)); // [6144, T]
                const size_t nb1_qkv = ggml_row_size(c_out->type, qkv_ch);
                const size_t qk_dim  = static_cast<size_t>(lm_lin_kh * lm_lin_kd);

                ggml_tensor * qc = ggml_view_4d(gctx, c_out, lm_lin_kd, lm_lin_kh, T, 1,
                                                ggml_row_size(c_out->type, lm_lin_kd), nb1_qkv, nb1_qkv * static_cast<size_t>(T), 0);
                ggml_tensor * kc = ggml_view_4d(gctx, c_out, lm_lin_kd, lm_lin_kh, T, 1,
                                                ggml_row_size(c_out->type, lm_lin_kd), nb1_qkv, nb1_qkv * static_cast<size_t>(T),
                                                ggml_row_size(c_out->type, qk_dim));
                ggml_tensor * vc = ggml_view_4d(gctx, c_out, lm_lin_vd, lm_lin_vh, T, 1,
                                                ggml_row_size(c_out->type, lm_lin_vd), nb1_qkv, nb1_qkv * static_cast<size_t>(T),
                                                ggml_row_size(c_out->type, 2u * qk_dim));
                qc = build_gdn_l2_norm(gctx, qc, lm_eps);
                kc = build_gdn_l2_norm(gctx, kc, lm_eps);

                ggml_tensor * ss_in  = ggml_reshape_4d(gctx, st.ssm_s[static_cast<size_t>(s_in_idx)][static_cast<size_t>(lin_idx)],
                                                       lm_lin_vd, lm_lin_vd, lm_lin_vh, 1);
                ggml_tensor * ss_out = st.ssm_s[static_cast<size_t>(s_out_idx)][static_cast<size_t>(lin_idx)];

                ggml_tensor * gdn_res = ggml_gated_delta_net_ext(gctx, qc, kc, vc, gate, beta, ss_in,
                                                                 nullptr, nullptr, nullptr, nullptr, false);
                ggml_tensor * y_gdn = ggml_view_4d(gctx, gdn_res, lm_lin_vd, lm_lin_vh, T, 1,
                                                   ggml_row_size(gdn_res->type, lm_lin_vd),
                                                   ggml_row_size(gdn_res->type, lm_lin_vd * lm_lin_vh),
                                                   ggml_row_size(gdn_res->type, lm_lin_vd * lm_lin_vh * T), 0);
                ggml_tensor * s_new = ggml_view_3d(gctx, gdn_res, lm_lin_vd, lm_lin_vd, lm_lin_vh,
                                                   ggml_row_size(gdn_res->type, lm_lin_vd),
                                                   ggml_row_size(gdn_res->type, lm_lin_vd * lm_lin_vd),
                                                   ggml_row_size(gdn_res->type, lm_lin_vd * lm_lin_vh * T));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, s_new, ss_out));

                ggml_tensor * z4 = ggml_reshape_4d(gctx, z, lm_lin_vd, lm_lin_vh, T, 1);
                ggml_tensor * gn = ggml_mul(gctx, rms_norm_w(gctx, y_gdn, ly.gdn_norm_w, lm_eps), ggml_silu(gctx, z4));
                attn_out = ggml_mul_mat(gctx, ly.out_w, ggml_reshape_2d(gctx, gn, lm_lin_vd * lm_lin_vh, T));
                ++lin_idx;
            } else {
                // Qwen3.5 full-attention: joint Q+Gate projection, Q/K RMSNorm, partial Neox RoPE, sigmoid gate
                ggml_tensor * q_full = ggml_mul_mat(gctx, ly.q_w, xn); // [8 * 512 = 4096, T]
                ggml_tensor * q = ggml_view_3d(gctx, q_full, lm_head_dim, lm_heads, T,
                                               sizeof(float) * static_cast<size_t>(lm_head_dim * 2),
                                               sizeof(float) * static_cast<size_t>(lm_head_dim * 2 * lm_heads), 0);
                ggml_tensor * gate = ggml_view_3d(gctx, q_full, lm_head_dim, lm_heads, T,
                                                  sizeof(float) * static_cast<size_t>(lm_head_dim * 2),
                                                  sizeof(float) * static_cast<size_t>(lm_head_dim * 2 * lm_heads),
                                                  sizeof(float) * static_cast<size_t>(lm_head_dim));
                gate = ggml_cont_2d(gctx, gate, lm_head_dim * lm_heads, T);

                q = rms_norm_w(gctx, ggml_cont(gctx, q), ly.q_norm_w, lm_eps);
                ggml_tensor * k = rms_norm_w(gctx, ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.k_w, xn), lm_head_dim, lm_kv_heads, T),
                                             ly.k_norm_w, lm_eps);
                ggml_tensor * v = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.v_w, xn), lm_head_dim, lm_kv_heads, T);

                q = ggml_rope_ext(gctx, q, t_pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX,
                                  0, lm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(gctx, k, t_pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX,
                                  0, lm_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor * kc = st.k_cache[static_cast<size_t>(full_idx)];
                ggml_tensor * vc = st.v_cache[static_cast<size_t>(full_idx)];
                ggml_tensor * k_dst = ggml_view_3d(gctx, kc, lm_head_dim, T, lm_kv_heads, kc->nb[1], kc->nb[2],
                                                   static_cast<size_t>(st.seq_pos) * kc->nb[1]);
                ggml_tensor * v_dst = ggml_view_3d(gctx, vc, lm_head_dim, T, lm_kv_heads, vc->nb[1], vc->nb[2],
                                                   static_cast<size_t>(st.seq_pos) * vc->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3), k_dst));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3), v_dst));

                ggml_tensor * kv_k = ggml_view_3d(gctx, kc, lm_head_dim, kv_len, lm_kv_heads, kc->nb[1], kc->nb[2], 0);
                ggml_tensor * kv_v = ggml_view_3d(gctx, vc, lm_head_dim, kv_len, lm_kv_heads, vc->nb[1], vc->nb[2], 0);
                ggml_tensor * qp   = ggml_permute(gctx, q, 0, 2, 1, 3);
                ggml_tensor * ao   = ggml_flash_attn_ext(gctx, qp, kv_k, kv_v, t_mask, attn_scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), lm_head_dim * lm_heads, T);
                ao = ggml_mul(gctx, ao, ggml_sigmoid(gctx, gate));
                attn_out = ggml_mul_mat(gctx, ly.o_w, ao);
                ++full_idx;
            }

            cur = ggml_add(gctx, cur, attn_out);
            ggml_tensor * rn = rms_norm_w(gctx, cur, ly.ln2_w, lm_eps);
            ggml_tensor * gu = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, ly.gate_w, rn), ggml_mul_mat(gctx, ly.up_w, rn));
            cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, ly.down_w, gu));

            const int layer_num = l + 1;
            if (taps && layer_num < depth) {
                if (layer_num == 8  && taps->h8)  { tap8  = select_tap(cur); ggml_set_output(tap8);  ggml_build_forward_expand(gf, tap8); }
                if (layer_num == 10 && taps->h10) { tap10 = select_tap(cur); ggml_set_output(tap10); ggml_build_forward_expand(gf, tap10); }
                if (layer_num == 12 && taps->h12) { tap12 = select_tap(cur); ggml_set_output(tap12); ggml_build_forward_expand(gf, tap12); }
                if (layer_num == 16 && taps->h16) { tap16 = select_tap(cur); ggml_set_output(tap16); ggml_build_forward_expand(gf, tap16); }
            }
        }

        // Final lm.norm (applied at BOTH depth=8 for StateHead and depth=24 for generation/Talker per hf.py:309!)
        ggml_tensor * normed = rms_norm_w(gctx, cur, lm_norm_w, lm_eps);
        ggml_tensor * tap_end = nullptr;
        if (taps && ((depth == 8 && taps->h8) || (depth == lm_layers && taps->h24))) {
            tap_end = select_tap(normed);
            ggml_set_output(tap_end);
            ggml_build_forward_expand(gf, tap_end);
        }

        ggml_tensor * logits_t = nullptr;
        if (want_logits && logits_out) {
            ggml_tensor * last_h = (T == 1)
                ? normed
                : ggml_cont(gctx, ggml_view_2d(gctx, normed, lm_hidden, 1, normed->nb[1],
                                               static_cast<size_t>(T - 1) * normed->nb[1]));
            logits_t = ggml_mul_mat(gctx, lm_embed_w, last_h); // [248320, 1]
            ggml_set_output(logits_t);
            ggml_build_forward_expand(gf, logits_t);
        } else if (!tap_end) {
            ggml_set_output(normed);
            ggml_build_forward_expand(gf, normed);
        }

        auto * allocr = get_allocr();
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(gctx); return false; }

        ggml_backend_tensor_set(t_emb, embeds, 0, static_cast<size_t>(T) * static_cast<size_t>(lm_hidden) * sizeof(float));
        std::vector<int32_t> pos_v(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) pos_v[static_cast<size_t>(i)] = st.seq_pos + i;
        ggml_backend_tensor_set(t_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));

        std::vector<ggml_fp16_t> mask(static_cast<size_t>(T) * static_cast<size_t>(kv_len));
        const ggml_fp16_t f0 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t fi = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < T; ++i) {
            const int qpos = st.seq_pos + i;
            for (int j = 0; j < kv_len; ++j) {
                mask[static_cast<size_t>(i) * static_cast<size_t>(kv_len) + static_cast<size_t>(j)] =
                    (j <= qpos) ? f0 : fi;
            }
        }
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(gctx); return false; }

        st.cur_slot = s_out_idx;
        st.seq_pos += T;

        auto read_tap = [&](ggml_tensor * src, std::vector<float> * dst) {
            if (!src || !dst) return;
            dst->resize(static_cast<size_t>(ggml_nelements(src)));
            ggml_backend_tensor_get(src, dst->data(), 0, dst->size() * sizeof(float));
        };
        if (taps && taps->h0) {
            if (taps->all_positions) {
                taps->h0->assign(embeds, embeds + static_cast<size_t>(T) * static_cast<size_t>(lm_hidden));
            } else {
                const float * last = embeds + static_cast<size_t>(T - 1) * static_cast<size_t>(lm_hidden);
                taps->h0->assign(last, last + lm_hidden);
            }
        }
        if (taps) {
            if (depth == 8 && taps->h8) read_tap(tap_end, taps->h8);
            else {
                read_tap(tap8,  taps->h8);
                read_tap(tap10, taps->h10);
                read_tap(tap12, taps->h12);
                read_tap(tap16, taps->h16);
                read_tap(tap_end, taps->h24);
            }
        }
        if (logits_t && logits_out) {
            logits_out->resize(static_cast<size_t>(lm_vocab));
            ggml_backend_tensor_get(logits_t, logits_out->data(), 0, logits_out->size() * sizeof(float));
        }

        ggml_free(gctx);
        return true;
    }

    // One 12-layer Qwen3 Talker step (prefill or decode)
    bool run_talker_step_locked(const float * embeds, int T, int pos0,
                                std::vector<float> & last_hidden_out,
                                std::vector<float> & q0_logits_out) const {
        if (!tk_loaded || T <= 0 || pos0 + T > kMaxTkSeq) return false;
        const size_t max_nodes = 2048u;
        ggml_context * gctx = ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
        if (!gctx) return false;
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

        const int kv_len = pos0 + T;
        ggml_tensor * t_emb  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tk_hidden, T);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
        ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kv_len, T);
        ggml_set_input(t_emb); ggml_set_input(t_pos); ggml_set_input(t_mask);

        ggml_tensor * cur = t_emb;
        const float scale = 1.0f / std::sqrt(static_cast<float>(tk_head_dim));
        for (int l = 0; l < tk_layers; ++l) {
            const auto & ly = tk_ly[static_cast<size_t>(l)];
            ggml_tensor * xn = rms_norm_w(gctx, cur, ly.ln1_w, tk_eps);
            ggml_tensor * q  = rms_norm_w(gctx, ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.q_w, xn), tk_head_dim, tk_heads, T), ly.q_norm_w, tk_eps);
            ggml_tensor * k  = rms_norm_w(gctx, ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.k_w, xn), tk_head_dim, tk_kv_heads, T), ly.k_norm_w, tk_eps);
            ggml_tensor * v  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.v_w, xn), tk_head_dim, tk_kv_heads, T);
            q = ggml_rope_ext(gctx, q, t_pos, nullptr, tk_head_dim, GGML_ROPE_TYPE_NEOX, 0, tk_rope_theta, 1, 0, 1, 0, 0);
            k = ggml_rope_ext(gctx, k, t_pos, nullptr, tk_head_dim, GGML_ROPE_TYPE_NEOX, 0, tk_rope_theta, 1, 0, 1, 0, 0);

            ggml_tensor * kc = tk_k_cache[static_cast<size_t>(l)];
            ggml_tensor * vc = tk_v_cache[static_cast<size_t>(l)];
            ggml_tensor * k_dst = ggml_view_3d(gctx, kc, tk_head_dim, T, tk_kv_heads, kc->nb[1], kc->nb[2], static_cast<size_t>(pos0) * kc->nb[1]);
            ggml_tensor * v_dst = ggml_view_3d(gctx, vc, tk_head_dim, T, tk_kv_heads, vc->nb[1], vc->nb[2], static_cast<size_t>(pos0) * vc->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3), k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3), v_dst));

            ggml_tensor * kv_k = ggml_view_3d(gctx, kc, tk_head_dim, kv_len, tk_kv_heads, kc->nb[1], kc->nb[2], 0);
            ggml_tensor * kv_v = ggml_view_3d(gctx, vc, tk_head_dim, kv_len, tk_kv_heads, vc->nb[1], vc->nb[2], 0);
            ggml_tensor * ao   = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q, 0, 2, 1, 3), kv_k, kv_v, t_mask, scale, 0.0f, 0.0f);
            ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), tk_heads * tk_head_dim, T);
            cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, ly.o_w, ao));

            ggml_tensor * rn = rms_norm_w(gctx, cur, ly.ln2_w, tk_eps);
            ggml_tensor * gu = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, ly.gate_w, rn), ggml_mul_mat(gctx, ly.up_w, rn));
            cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, ly.down_w, gu));
        }

        ggml_tensor * last_h = (T == 1)
            ? cur
            : ggml_cont(gctx, ggml_view_2d(gctx, cur, tk_hidden, 1, cur->nb[1], static_cast<size_t>(T - 1) * cur->nb[1]));
        last_h = rms_norm_w(gctx, last_h, tk_norm_w, tk_eps);
        ggml_tensor * q0_log = ggml_mul_mat(gctx, tk_q0_head_w, last_h);
        ggml_set_output(last_h);
        ggml_set_output(q0_log);
        ggml_build_forward_expand(gf, last_h);
        ggml_build_forward_expand(gf, q0_log);

        auto * allocr = get_allocr();
        if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(gctx); return false; }

        ggml_backend_tensor_set(t_emb, embeds, 0, static_cast<size_t>(T) * static_cast<size_t>(tk_hidden) * sizeof(float));
        std::vector<int32_t> pos_v(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) pos_v[static_cast<size_t>(i)] = pos0 + i;
        ggml_backend_tensor_set(t_pos, pos_v.data(), 0, pos_v.size() * sizeof(int32_t));
        std::vector<ggml_fp16_t> mask(static_cast<size_t>(T) * static_cast<size_t>(kv_len));
        const ggml_fp16_t f0 = ggml_fp32_to_fp16(0.0f), fi = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < kv_len; ++j)
                mask[static_cast<size_t>(i) * static_cast<size_t>(kv_len) + static_cast<size_t>(j)] = (j <= pos0 + i) ? f0 : fi;
        ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(gctx); return false; }
        last_hidden_out.resize(static_cast<size_t>(tk_hidden));
        q0_logits_out.resize(static_cast<size_t>(tk_cb_size));
        ggml_backend_tensor_get(last_h, last_hidden_out.data(), 0, last_hidden_out.size() * sizeof(float));
        ggml_backend_tensor_get(q0_log, q0_logits_out.data(), 0, q0_logits_out.size() * sizeof(float));
        ggml_free(gctx);
        return true;
    }

    // 5-Group Parallel ResidualPredictor (2-layer Qwen3): predicts all 15 residual codebooks
    // in just 5 transformer steps ([1], [2,3], [4,5,6], [7,8,9,10], [11,12,13,14,15])!
    bool run_residual_predictor_locked(const float * talker_h, int32_t q0,
                                       int32_t codes_out[16], std::mt19937 & rng) const {
        static constexpr int kGroupStart[5] = {1, 2, 4, 7, 11};
        static constexpr int kGroupLen[5]   = {1, 2, 3, 4, 5};
        codes_out[0] = q0;

        std::vector<float> step_emb(static_cast<size_t>(2 * tk_hidden));
        std::memcpy(step_emb.data(), talker_h, static_cast<size_t>(tk_hidden) * sizeof(float));
        tk_cb_embs[0].copy_row_to(q0, step_emb.data() + tk_hidden);

        const float scale = 1.0f / std::sqrt(static_cast<float>(tk_head_dim));
        int rp_pos = 0;

        for (int g = 0; g < 5; ++g) {
            const int T = (g == 0) ? 2 : 1;
            const int kv_len = rp_pos + T;
            const int c0 = kGroupStart[g];
            const int cn = kGroupLen[g];

            const size_t max_nodes = 512u;
            ggml_context * gctx = ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true});
            if (!gctx) return false;
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);

            ggml_tensor * t_emb  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tk_hidden, T);
            ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);
            ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kv_len, T);
            ggml_set_input(t_emb); ggml_set_input(t_pos); ggml_set_input(t_mask);

            ggml_tensor * cur = t_emb;
            for (int l = 0; l < rp_layers; ++l) {
                const auto & ly = rp_ly[static_cast<size_t>(l)];
                ggml_tensor * xn = rms_norm_w(gctx, cur, ly.ln1_w, tk_eps);
                ggml_tensor * q  = rms_norm_w(gctx, ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.q_w, xn), tk_head_dim, tk_heads, T), ly.q_norm_w, tk_eps);
                ggml_tensor * k  = rms_norm_w(gctx, ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.k_w, xn), tk_head_dim, tk_kv_heads, T), ly.k_norm_w, tk_eps);
                ggml_tensor * v  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, ly.v_w, xn), tk_head_dim, tk_kv_heads, T);
                q = ggml_rope_ext(gctx, q, t_pos, nullptr, tk_head_dim, GGML_ROPE_TYPE_NEOX, 0, tk_rope_theta, 1, 0, 1, 0, 0);
                k = ggml_rope_ext(gctx, k, t_pos, nullptr, tk_head_dim, GGML_ROPE_TYPE_NEOX, 0, tk_rope_theta, 1, 0, 1, 0, 0);

                ggml_tensor * kc = rp_k_cache[static_cast<size_t>(l)];
                ggml_tensor * vc = rp_v_cache[static_cast<size_t>(l)];
                ggml_tensor * k_dst = ggml_view_3d(gctx, kc, tk_head_dim, T, tk_kv_heads, kc->nb[1], kc->nb[2], static_cast<size_t>(rp_pos) * kc->nb[1]);
                ggml_tensor * v_dst = ggml_view_3d(gctx, vc, tk_head_dim, T, tk_kv_heads, vc->nb[1], vc->nb[2], static_cast<size_t>(rp_pos) * vc->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, k, 0, 2, 1, 3), k_dst));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, v, 0, 2, 1, 3), v_dst));

                ggml_tensor * kv_k = ggml_view_3d(gctx, kc, tk_head_dim, kv_len, tk_kv_heads, kc->nb[1], kc->nb[2], 0);
                ggml_tensor * kv_v = ggml_view_3d(gctx, vc, tk_head_dim, kv_len, tk_kv_heads, vc->nb[1], vc->nb[2], 0);
                ggml_tensor * ao   = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q, 0, 2, 1, 3), kv_k, kv_v, t_mask, scale, 0.0f, 0.0f);
                ao = ggml_reshape_2d(gctx, ggml_is_contiguous(ao) ? ao : ggml_cont(gctx, ao), tk_heads * tk_head_dim, T);
                cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, ly.o_w, ao));

                ggml_tensor * rn = rms_norm_w(gctx, cur, ly.ln2_w, tk_eps);
                ggml_tensor * gu = ggml_swiglu_split(gctx, ggml_mul_mat(gctx, ly.gate_w, rn), ggml_mul_mat(gctx, ly.up_w, rn));
                cur = ggml_add(gctx, cur, ggml_mul_mat(gctx, ly.down_w, gu));
            }

            ggml_tensor * last_h = (T == 1)
                ? cur
                : ggml_cont(gctx, ggml_view_2d(gctx, cur, tk_hidden, 1, cur->nb[1], cur->nb[1]));
            last_h = rms_norm_w(gctx, last_h, rp_norm_w, tk_eps);

            // Predict ALL codebooks in this parallel group in ONE single graph submit!
            std::vector<ggml_tensor *> out_logs(static_cast<size_t>(cn));
            for (int j = 0; j < cn; ++j) {
                out_logs[static_cast<size_t>(j)] = ggml_mul_mat(gctx, rp_head_w[static_cast<size_t>(c0 - 1 + j)], last_h);
                ggml_set_output(out_logs[static_cast<size_t>(j)]);
                ggml_build_forward_expand(gf, out_logs[static_cast<size_t>(j)]);
            }

            auto * allocr = get_allocr();
            if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) { ggml_free(gctx); return false; }

            ggml_backend_tensor_set(t_emb, step_emb.data(), 0, static_cast<size_t>(T * tk_hidden) * sizeof(float));
            int32_t pv[2] = {rp_pos, rp_pos + 1};
            ggml_backend_tensor_set(t_pos, pv, 0, static_cast<size_t>(T) * sizeof(int32_t));
            std::vector<ggml_fp16_t> mask(static_cast<size_t>(T) * static_cast<size_t>(kv_len));
            const ggml_fp16_t f0 = ggml_fp32_to_fp16(0.0f), fi = ggml_fp32_to_fp16(-INFINITY);
            for (int i = 0; i < T; ++i)
                for (int j = 0; j < kv_len; ++j)
                    mask[static_cast<size_t>(i) * static_cast<size_t>(kv_len) + static_cast<size_t>(j)] = (j <= rp_pos + i) ? f0 : fi;
            ggml_backend_tensor_set(t_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_free(gctx); return false; }

            const float gtemp = (static_cast<size_t>(g) < rp_group_temps.size()) ? rp_group_temps[static_cast<size_t>(g)] : 0.25f;
            std::vector<float> lbuf(static_cast<size_t>(tk_cb_size));
            std::fill(step_emb.begin(), step_emb.begin() + tk_hidden, 0.0f);
            for (int j = 0; j < cn; ++j) {
                ggml_backend_tensor_get(out_logs[static_cast<size_t>(j)], lbuf.data(), 0, lbuf.size() * sizeof(float));
                const int cb_idx = c0 + j;
                const int32_t tok = sample_logits(lbuf.data(), tk_cb_size, gtemp, rp_top_k, rng);
                codes_out[cb_idx] = tok;
                if (g < 4) {
                    tk_cb_embs[static_cast<size_t>(cb_idx)].add_row_to(tok, step_emb.data());
                }
            }
            ggml_free(gctx);
            rp_pos += T;
        }
        return true;
    }
};

// =============================================================================
// Public API Implementation
// =============================================================================

EdgeInOmniModel::EdgeInOmniModel() : impl_(std::make_unique<Impl>()) {}
EdgeInOmniModel::~EdgeInOmniModel() = default;
void EdgeInOmniModel::unload() { if (impl_) impl_->reset(); }
bool EdgeInOmniModel::is_loaded() const noexcept { return impl_ && impl_->lm_wbuf != nullptr; }
bool EdgeInOmniModel::has_audio_encoder() const noexcept { return impl_ && impl_->aud_loaded; }
bool EdgeInOmniModel::has_duplex_heads() const noexcept { return impl_ && impl_->state_head.loaded && impl_->decision_head.loaded; }
bool EdgeInOmniModel::has_talker() const noexcept { return impl_ && impl_->tk_loaded; }
bool EdgeInOmniModel::has_decoder() const noexcept { return impl_ && impl_->decoder.is_loaded(); }
const std::string & EdgeInOmniModel::backend_name() const noexcept { return impl_->bname; }
size_t EdgeInOmniModel::weight_bytes() const noexcept { return impl_ ? impl_->total_wbytes : 0; }

int EdgeInOmniModel::mel_token_count(int mel_frames) noexcept {
    if (mel_frames <= 0) return 0;
    const int chunks = mel_frames / 100;
    const int tail   = mel_frames % 100;
    return 13 * chunks + (tail + 7) / 8;
}

std::vector<float> EdgeInOmniModel::extract_running_whisper_mel(std::span<const float> pcm_16k, int & out_frames) {
    out_frames = 0;
    if (pcm_16k.empty()) return {};

    const auto & dft = whisper_dft();
    constexpr int kNfft = 400;
    constexpr int kHop  = 160;
    constexpr int kPad  = kNfft / 2; // 200
    constexpr int kFreq = 201;
    constexpr int kMels = 128;

    const int N = static_cast<int>(pcm_16k.size());
    const int n_frames = N / kHop; // matches torch.stft(..., center=True)[..., :-1]
    if (n_frames <= 0) return {};

    // Center reflect-padding matching torch.stft(center=True)
    auto sample_at = [&](int idx) -> float {
        int i = idx - kPad;
        if (N <= 1) return pcm_16k[0];
        while (i < 0 || i >= N) {
            if (i < 0) i = -i;
            if (i >= N) i = 2 * (N - 1) - i;
        }
        return pcm_16k[static_cast<size_t>(i)];
    };

    std::vector<float> mel(static_cast<size_t>(kMels) * static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> frame(kNfft);
    std::vector<float> power(kFreq);
    std::vector<float> frame_max(static_cast<size_t>(n_frames), -1e9f);

    for (int f = 0; f < n_frames; ++f) {
        const int base = f * kHop;
        for (int n = 0; n < kNfft; ++n) {
            frame[static_cast<size_t>(n)] = sample_at(base + n) * dft.hann[static_cast<size_t>(n)];
        }
        for (int k = 0; k < kFreq; ++k) {
            const float * cr = dft.cos_tbl.data() + static_cast<size_t>(k) * kNfft;
            const float * sr = dft.sin_tbl.data() + static_cast<size_t>(k) * kNfft;
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < kNfft; ++n) {
                re += frame[static_cast<size_t>(n)] * cr[n];
                im += frame[static_cast<size_t>(n)] * sr[n];
            }
            power[static_cast<size_t>(k)] = re * re + im * im;
        }
        float mx = -1e9f;
        for (int m = 0; m < kMels; ++m) {
            const float * fb = dft.mel_fb.data() + static_cast<size_t>(m) * kFreq;
            float s = 0.0f;
            for (int k = 0; k < kFreq; ++k) s += fb[k] * power[static_cast<size_t>(k)];
            const float lg = std::log10(std::max(1e-10f, s));
            mel[static_cast<size_t>(m) * static_cast<size_t>(n_frames) + static_cast<size_t>(f)] = lg;
            mx = std::max(mx, lg);
        }
        frame_max[static_cast<size_t>(f)] = mx;
    }

    // RunningWhisper causal 1-second (100-frame) block-peak floor
    constexpr int kBlock = 100;
    const int n_blocks = (n_frames + kBlock - 1) / kBlock;
    float running_peak = -1e9f;
    for (int b = 0; b < n_blocks; ++b) {
        const int f0 = b * kBlock;
        const int f1 = std::min(n_frames, f0 + kBlock);
        float bmax = -1e9f;
        for (int f = f0; f < f1; ++f) bmax = std::max(bmax, frame_max[static_cast<size_t>(f)]);
        running_peak = std::max(running_peak, bmax);
        const float floor_v = running_peak - 8.0f;
        for (int m = 0; m < kMels; ++m) {
            float * row = mel.data() + static_cast<size_t>(m) * static_cast<size_t>(n_frames);
            for (int f = f0; f < f1; ++f) {
                row[f] = (std::max(row[f], floor_v) + 4.0f) * 0.25f;
            }
        }
    }

    out_frames = n_frames;
    return mel;
}

bool EdgeInOmniModel::load(const std::string & thinker_gguf,
                           const std::string & audio_gguf,
                           const std::string & duplex_gguf,
                           const std::string & decoder_gguf,
                           EdgeInLoadOptions   opts,
                           std::string *       err) {
    impl_->reset();
    impl_->backend = init_edgein_backend(opts, impl_->owns_backend, impl_->bname);
    impl_->is_gpu  = backend_is_gpu(impl_->backend);
    impl_->max_seq_len = std::max(128, opts.max_seq_len);
    if (opts.shared_allocr) impl_->shared_allocr = static_cast<ggml_gallocr_t>(opts.shared_allocr);
    if (!impl_->backend) {
        if (err) *err = "EdgeInOmniModel: failed to initialize backend";
        return false;
    }

    auto load_gguf_weights = [&](const std::string & path,
                                 ggml_context *& wctx,
                                 ggml_backend_buffer_t & wbuf,
                                 const std::function<bool(const char *)> & keep_on_device,
                                 gguf_context *& out_gctx,
                                 ggml_context *& out_meta,
                                 const std::function<void(ggml_context *)> & extra_tensors = {}) -> bool {
        out_meta = nullptr;
        gguf_init_params gp{/*no_alloc=*/true, &out_meta};
        out_gctx = gguf_init_from_file(path.c_str(), gp);
        if (!out_gctx || !out_meta) {
            if (err) *err = "EdgeInOmniModel: failed to open GGUF: " + path;
            if (out_gctx) { gguf_free(out_gctx); out_gctx = nullptr; }
            if (out_meta) { ggml_free(out_meta); out_meta = nullptr; }
            return false;
        }
        const int64_t nt = gguf_get_n_tensors(out_gctx);
        wctx = ggml_init({ggml_tensor_overhead() * (static_cast<size_t>(nt) + 16u), nullptr, true});
        for (int64_t i = 0; i < nt; ++i) {
            const char * nm = gguf_get_tensor_name(out_gctx, i);
            if (!keep_on_device(nm)) continue;
            ggml_tensor * src = ggml_get_tensor(out_meta, nm);
            if (!src) continue;
            ggml_tensor * dst = ggml_dup_tensor(wctx, src);
            ggml_set_name(dst, nm);
        }
        if (extra_tensors) extra_tensors(wctx);
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, impl_->backend);
        if (!wbuf) {
            if (err) *err = "EdgeInOmniModel: backend alloc failed for " + path;
            gguf_free(out_gctx); ggml_free(out_meta); out_gctx = nullptr; out_meta = nullptr;
            return false;
        }
        impl_->total_wbytes += ggml_backend_buffer_get_size(wbuf);
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "EdgeInOmniModel: cannot reopen " + path;
            gguf_free(out_gctx); ggml_free(out_meta); out_gctx = nullptr; out_meta = nullptr;
            return false;
        }
        const size_t data_off = gguf_get_data_offset(out_gctx);
        std::vector<uint8_t> staging;
        for (int64_t i = 0; i < nt; ++i) {
            const char * nm = gguf_get_tensor_name(out_gctx, i);
            ggml_tensor * dst = ggml_get_tensor(wctx, nm);
            if (!dst) continue;
            const size_t sz  = gguf_get_tensor_size(out_gctx, i);
            const size_t off = data_off + gguf_get_tensor_offset(out_gctx, i);
            staging.resize(sz);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
            ggml_backend_tensor_set(dst, staging.data(), 0, sz);
        }
        return true;
    };

    // 1. Load Thinker (Qwen3.5-2B)
    {
        gguf_context * gctx = nullptr;
        ggml_context * meta = nullptr;
        if (!load_gguf_weights(thinker_gguf, impl_->lm_wctx, impl_->lm_wbuf, [](const char *) { return true; }, gctx, meta)) {
            impl_->reset();
            return false;
        }
        impl_->lm_layers     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.n_layers", 24));
        impl_->lm_hidden     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.hidden_size", 2048));
        impl_->lm_inter      = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.intermediate_size", 6144));
        impl_->lm_vocab      = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.vocab_size", 248320));
        impl_->lm_heads      = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.n_heads", 8));
        impl_->lm_kv_heads   = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.n_kv_heads", 2));
        impl_->lm_head_dim   = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.head_dim", 256));
        impl_->lm_full_int   = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.full_attn_interval", 4));
        impl_->lm_conv_k     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.lin_conv_kernel", 4));
        impl_->lm_lin_kh     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.lin_k_heads", 16));
        impl_->lm_lin_vh     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.lin_v_heads", 16));
        impl_->lm_lin_kd     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.lin_k_dim", 128));
        impl_->lm_lin_vd     = static_cast<int>(get_u32_kv(gctx, "edgein_thinker.lin_v_dim", 128));
        impl_->lm_eps        = get_f32_kv(gctx, "edgein_thinker.rms_norm_eps", 1e-6f);
        impl_->lm_rope_theta = get_f32_kv(gctx, "edgein_thinker.rope_theta", 10000000.0f);
        impl_->lm_rot_frac   = get_f32_kv(gctx, "edgein_thinker.partial_rotary_factor", 0.25f);
        impl_->audio_pad_id  = static_cast<int32_t>(get_u32_kv(gctx, "edgein_thinker.audio_pad_id", 248076));
        auto sp_ids = get_i32_arr_kv(gctx, "edgein_thinker.audio_special_ids", {248070, 248071, 248076});
        if (sp_ids.size() >= 3) {
            impl_->audio_special_ids = {sp_ids[0], sp_ids[1], sp_ids[2]};
        }
        impl_->qa_prompt    = get_str_kv(gctx, "edgein_thinker.qa_prompt", impl_->qa_prompt);
        impl_->reply_prompt = get_str_kv(gctx, "edgein_thinker.reply_prompt", impl_->reply_prompt);

        if (!impl_->tokenizer.load_from_gguf(gctx, err)) {
            gguf_free(gctx); ggml_free(meta); impl_->reset(); return false;
        }

        // Keep host copy of lm.embed.w for fast CPU embedding lookup
        {
            const int64_t tid = gguf_find_tensor(gctx, "lm.embed.w");
            ggml_tensor * tm = ggml_get_tensor(meta, "lm.embed.w");
            if (tid >= 0 && tm) {
                impl_->lm_embed_host.rows = static_cast<int>(tm->ne[1]);
                impl_->lm_embed_host.dim  = static_cast<int>(tm->ne[0]);
                impl_->lm_embed_host.type = tm->type;
                const size_t sz = gguf_get_tensor_size(gctx, tid);
                impl_->lm_embed_host.row_bytes = sz / static_cast<size_t>(impl_->lm_embed_host.rows);
                impl_->lm_embed_host.data.resize(sz);
                std::ifstream ifs(thinker_gguf, std::ios::binary);
                ifs.seekg(static_cast<std::streamoff>(gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid)));
                ifs.read(reinterpret_cast<char *>(impl_->lm_embed_host.data.data()), static_cast<std::streamsize>(sz));
            }
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->lm_wctx, nm.c_str());
            if (!t) throw std::runtime_error("EdgeIn Thinker missing tensor: " + nm);
            return t;
        };
        try {
            impl_->lm_embed_w = req("lm.embed.w");
            impl_->lm_norm_w  = req("lm.norm.w");
            impl_->lm_ly.resize(static_cast<size_t>(impl_->lm_layers));
            for (int l = 0; l < impl_->lm_layers; ++l) {
                auto & ly = impl_->lm_ly[static_cast<size_t>(l)];
                const std::string p = "lm.l" + std::to_string(l) + ".";
                ly.is_full_attn = ((l + 1) % impl_->lm_full_int == 0);
                ly.ln1_w  = req(p + "ln1.w");
                ly.ln2_w  = req(p + "ln2.w");
                ly.gate_w = req(p + "gate.w");
                ly.up_w   = req(p + "up.w");
                ly.down_w = req(p + "down.w");
                if (!ly.is_full_attn) {
                    ly.qkv_w      = req(p + "qkv.w");
                    ly.z_w        = req(p + "z.w");
                    ly.a_w        = req(p + "a.w");
                    ly.b_w        = req(p + "b.w");
                    ly.conv_w     = req(p + "conv.w");
                    ly.dt_b       = req(p + "dt.b");
                    ly.neg_a      = req(p + "neg_a");
                    ly.gdn_norm_w = req(p + "gdn_norm.w");
                    ly.out_w      = req(p + "out.w");
                } else {
                    ly.q_w      = req(p + "q.w");
                    ly.k_w      = req(p + "k.w");
                    ly.v_w      = req(p + "v.w");
                    ly.o_w      = req(p + "o.w");
                    ly.q_norm_w = req(p + "q_norm.w");
                    ly.k_norm_w = req(p + "k_norm.w");
                }
            }
        } catch (const std::exception & ex) {
            if (err) *err = ex.what();
            gguf_free(gctx); ggml_free(meta); impl_->reset(); return false;
        }
        gguf_free(gctx);
        ggml_free(meta);

        if (!impl_->alloc_thinker_state(impl_->lm_state, impl_->lm_layers, impl_->max_seq_len) ||
            !impl_->alloc_thinker_state(impl_->lm_state8, std::min(8, impl_->lm_layers), 128)) {
            if (err) *err = "EdgeInOmniModel: Thinker state allocation failed";
            impl_->reset();
            return false;
        }
    }

    // 2. Optional Audio Encoder GGUF
    if (!audio_gguf.empty()) {
        gguf_context * gctx = nullptr;
        ggml_context * meta = nullptr;
        auto add_pos = [&](ggml_context * wctx) {
            impl_->aud_pos_emb = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 1024, 1500);
            ggml_set_name(impl_->aud_pos_emb, "aud.pos_emb");
        };
        if (!load_gguf_weights(audio_gguf, impl_->aud_wctx, impl_->aud_wbuf,
                               [](const char * nm) { return std::strcmp(nm, "aud.special.w") != 0; },
                               gctx, meta, add_pos)) {
            impl_->reset();
            return false;
        }
        impl_->aud_layers         = static_cast<int>(get_u32_kv(gctx, "edgein_audio.encoder_layers", 24));
        impl_->aud_d_model        = static_cast<int>(get_u32_kv(gctx, "edgein_audio.d_model", 1024));
        impl_->aud_heads          = static_cast<int>(get_u32_kv(gctx, "edgein_audio.encoder_heads", 16));
        impl_->aud_ffn            = static_cast<int>(get_u32_kv(gctx, "edgein_audio.encoder_ffn_dim", 4096));
        impl_->aud_n_window       = static_cast<int>(get_u32_kv(gctx, "edgein_audio.n_window", 50));
        impl_->aud_n_window_infer = static_cast<int>(get_u32_kv(gctx, "edgein_audio.n_window_infer", 800));
        impl_->align_out_scale    = get_f32_kv(gctx, "edgein_audio.align_out_scale", 1.0f);

        auto pos_data = build_sinusoids_pos(1500, impl_->aud_d_model);
        ggml_backend_tensor_set(impl_->aud_pos_emb, pos_data.data(), 0, pos_data.size() * sizeof(float));

        {
            std::ifstream ifs(audio_gguf, std::ios::binary);
            impl_->audio_special_host = read_gguf_f32(ifs, gguf_get_data_offset(gctx), gctx, meta, "aud.special.w");
        }

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->aud_wctx, nm.c_str());
            if (!t) throw std::runtime_error("EdgeIn Audio missing tensor: " + nm);
            return t;
        };
        try {
            impl_->aud_conv1_w    = req("aud.conv2d1.w"); impl_->aud_conv1_b = req("aud.conv2d1.b");
            impl_->aud_conv2_w    = req("aud.conv2d2.w"); impl_->aud_conv2_b = req("aud.conv2d2.b");
            impl_->aud_conv3_w    = req("aud.conv2d3.w"); impl_->aud_conv3_b = req("aud.conv2d3.b");
            impl_->aud_conv_out_w = req("aud.conv_out.w");
            impl_->aud_ln_post_w  = req("aud.ln_post.w"); impl_->aud_ln_post_b = req("aud.ln_post.b");
            impl_->aud_proj1_w    = req("aud.proj1.w");   impl_->aud_proj1_b   = req("aud.proj1.b");
            impl_->aud_proj2_w    = req("aud.proj2.w");   impl_->aud_proj2_b   = req("aud.proj2.b");
            impl_->align_norm_w   = req("align.norm.w");  impl_->align_norm_b  = req("align.norm.b");
            impl_->align_proj_w   = req("align.proj.w");  impl_->align_proj_b  = req("align.proj.b");
            impl_->align_proj2_w  = req("align.proj2.w"); impl_->align_proj2_b = req("align.proj2.b");
            impl_->aud_ly.resize(static_cast<size_t>(impl_->aud_layers));
            for (int l = 0; l < impl_->aud_layers; ++l) {
                auto & ly = impl_->aud_ly[static_cast<size_t>(l)];
                const std::string p = "aud.l" + std::to_string(l) + ".";
                ly.ln1_w = req(p + "ln1.w"); ly.ln1_b = req(p + "ln1.b");
                ly.ln2_w = req(p + "ln2.w"); ly.ln2_b = req(p + "ln2.b");
                ly.q_w = req(p + "q.w"); ly.q_b = req(p + "q.b");
                ly.k_w = req(p + "k.w"); ly.k_b = req(p + "k.b");
                ly.v_w = req(p + "v.w"); ly.v_b = req(p + "v.b");
                ly.o_w = req(p + "o.w"); ly.o_b = req(p + "o.b");
                ly.fc1_w = req(p + "fc1.w"); ly.fc1_b = req(p + "fc1.b");
                ly.fc2_w = req(p + "fc2.w"); ly.fc2_b = req(p + "fc2.b");
            }
        } catch (const std::exception & ex) {
            if (err) *err = ex.what();
            gguf_free(gctx); ggml_free(meta); impl_->reset(); return false;
        }
        gguf_free(gctx);
        ggml_free(meta);
        impl_->aud_loaded = true;
    }

    // 3. Optional Duplex GGUF (Talker + 5-group ResidualPredictor + StateHead + DecisionHead)
    if (!duplex_gguf.empty()) {
        gguf_context * gctx = nullptr;
        ggml_context * meta = nullptr;
        auto keep_dev = [](const char * nm) {
            // Keep DecisionHead (dh.*), tiny StateHead index lookup tables, and Talker host buffers on CPU!
            if (std::strncmp(nm, "dh.", 3) == 0) return false;
            if (std::strcmp(nm, "sh.cls") == 0 || std::strcmp(nm, "sh.pos") == 0 ||
                std::strcmp(nm, "sh.flag.w") == 0 || std::strcmp(nm, "sh.since.w") == 0 ||
                std::strcmp(nm, "sh.since_bc.w") == 0) return false;
            if (std::strncmp(nm, "tk.cb_emb.", 10) == 0) return false;
            if (std::strcmp(nm, "tk.text_proj.w") == 0 || std::strcmp(nm, "tk.text_proj.b") == 0 ||
                std::strcmp(nm, "tk.eos_head.w") == 0 || std::strcmp(nm, "tk.read_head.w") == 0 ||
                std::strcmp(nm, "tk.read_head.b") == 0 || std::strcmp(nm, "tk.codec_bos") == 0 ||
                std::strcmp(nm, "tk.prefix") == 0 || std::strcmp(nm, "tk.tts_eos") == 0 ||
                std::strcmp(nm, "tk.tts_pad") == 0) return false;
            return true;
        };
        if (!load_gguf_weights(duplex_gguf, impl_->tk_wctx, impl_->tk_wbuf, keep_dev, gctx, meta)) {
            impl_->reset();
            return false;
        }

        impl_->tk_layers     = static_cast<int>(get_u32_kv(gctx, "edgein_talker.n_layers", 12));
        impl_->tk_hidden     = static_cast<int>(get_u32_kv(gctx, "edgein_talker.hidden_size", 1024));
        impl_->tk_inter      = static_cast<int>(get_u32_kv(gctx, "edgein_talker.intermediate_size", 3072));
        impl_->tk_heads      = static_cast<int>(get_u32_kv(gctx, "edgein_talker.n_heads", 16));
        impl_->tk_kv_heads   = static_cast<int>(get_u32_kv(gctx, "edgein_talker.n_kv_heads", 8));
        impl_->tk_head_dim   = static_cast<int>(get_u32_kv(gctx, "edgein_talker.head_dim", 128));
        impl_->tk_cb_size    = static_cast<int>(get_u32_kv(gctx, "edgein_talker.codebook_size", 2048));
        impl_->tk_num_groups = static_cast<int>(get_u32_kv(gctx, "edgein_talker.num_code_groups", 16));
        impl_->tk_feat_w     = static_cast<int>(get_u32_kv(gctx, "edgein_talker.feature_width", 6144));
        impl_->rp_layers     = static_cast<int>(get_u32_kv(gctx, "edgein_talker.rp_layers", 2));
        impl_->rp_inter      = static_cast<int>(get_u32_kv(gctx, "edgein_talker.rp_inter_size", 1664));
        impl_->rp_group_temps = get_f32_arr_kv(gctx, "edgein_talker.rp_group_temps", {0.3f, 0.3f, 0.3f, 0.2f, 0.2f});
        impl_->rp_top_k      = static_cast<int>(get_u32_kv(gctx, "edgein_talker.rp_top_k", 50));
        impl_->tk_top_k      = static_cast<int>(get_u32_kv(gctx, "edgein_talker.top_k", 50));
        impl_->tk_temp       = get_f32_kv(gctx, "edgein_talker.temperature", 0.9f);
        impl_->tk_rep_pen    = get_f32_kv(gctx, "edgein_talker.repetition_penalty", 1.05f);
        impl_->tk_eps        = get_f32_kv(gctx, "edgein_talker.rms_norm_eps", 1e-6f);
        impl_->tk_rope_theta = get_f32_kv(gctx, "edgein_talker.rope_theta", 1000000.0f);

        auto req = [&](const std::string & nm) -> ggml_tensor * {
            ggml_tensor * t = ggml_get_tensor(impl_->tk_wctx, nm.c_str());
            if (!t) throw std::runtime_error("EdgeIn Duplex missing tensor: " + nm);
            return t;
        };
        try {
            impl_->tk_ly.resize(static_cast<size_t>(impl_->tk_layers));
            for (int l = 0; l < impl_->tk_layers; ++l) {
                auto & ly = impl_->tk_ly[static_cast<size_t>(l)];
                const std::string p = "tk.l" + std::to_string(l) + ".";
                ly.ln1_w = req(p + "ln1.w"); ly.ln2_w = req(p + "ln2.w");
                ly.q_norm_w = req(p + "q_norm.w"); ly.k_norm_w = req(p + "k_norm.w");
                ly.q_w = req(p + "q.w"); ly.k_w = req(p + "k.w"); ly.v_w = req(p + "v.w"); ly.o_w = req(p + "o.w");
                ly.gate_w = req(p + "gate.w"); ly.up_w = req(p + "up.w"); ly.down_w = req(p + "down.w");
            }
            impl_->tk_norm_w    = req("tk.norm.w");
            impl_->tk_q0_head_w = req("tk.q0_head.w");

            impl_->rp_ly.resize(static_cast<size_t>(impl_->rp_layers));
            for (int l = 0; l < impl_->rp_layers; ++l) {
                auto & ly = impl_->rp_ly[static_cast<size_t>(l)];
                const std::string p = "rp.l" + std::to_string(l) + ".";
                ly.ln1_w = req(p + "ln1.w"); ly.ln2_w = req(p + "ln2.w");
                ly.q_norm_w = req(p + "q_norm.w"); ly.k_norm_w = req(p + "k_norm.w");
                ly.q_w = req(p + "q.w"); ly.k_w = req(p + "k.w"); ly.v_w = req(p + "v.w"); ly.o_w = req(p + "o.w");
                ly.gate_w = req(p + "gate.w"); ly.up_w = req(p + "up.w"); ly.down_w = req(p + "down.w");
            }
            impl_->rp_norm_w = req("rp.norm.w");
            impl_->rp_head_w.resize(15);
            for (int c = 0; c < 15; ++c) impl_->rp_head_w[static_cast<size_t>(c)] = req("rp.head." + std::to_string(c) + ".w");
        } catch (const std::exception & ex) {
            if (err) *err = ex.what();
            gguf_free(gctx); ggml_free(meta); impl_->reset(); return false;
        }

        // Allocate Talker & ResidualPredictor KV caches on backend
        {
            const size_t nt = static_cast<size_t>(impl_->tk_layers + impl_->rp_layers) * 2u + 4u;
            impl_->tk_kvctx = ggml_init({ggml_tensor_overhead() * nt, nullptr, true});
            impl_->tk_k_cache.resize(static_cast<size_t>(impl_->tk_layers));
            impl_->tk_v_cache.resize(static_cast<size_t>(impl_->tk_layers));
            for (int l = 0; l < impl_->tk_layers; ++l) {
                impl_->tk_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->tk_kvctx, GGML_TYPE_F16, impl_->tk_head_dim, Impl::kMaxTkSeq, impl_->tk_kv_heads);
                impl_->tk_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->tk_kvctx, GGML_TYPE_F16, impl_->tk_head_dim, Impl::kMaxTkSeq, impl_->tk_kv_heads);
            }
            impl_->rp_k_cache.resize(static_cast<size_t>(impl_->rp_layers));
            impl_->rp_v_cache.resize(static_cast<size_t>(impl_->rp_layers));
            for (int l = 0; l < impl_->rp_layers; ++l) {
                impl_->rp_k_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->tk_kvctx, GGML_TYPE_F16, impl_->tk_head_dim, Impl::kMaxRpSeq, impl_->tk_kv_heads);
                impl_->rp_v_cache[static_cast<size_t>(l)] = ggml_new_tensor_3d(impl_->tk_kvctx, GGML_TYPE_F16, impl_->tk_head_dim, Impl::kMaxRpSeq, impl_->tk_kv_heads);
            }
            impl_->tk_kvbuf = ggml_backend_alloc_ctx_tensors(impl_->tk_kvctx, impl_->backend);
            if (!impl_->tk_kvbuf) {
                if (err) *err = "EdgeIn Duplex KV alloc failed";
                gguf_free(gctx); ggml_free(meta); impl_->reset(); return false;
            }
        }

        // Load host-side Talker buffers, 16 F16 codec embeddings, StateHead, and DecisionHead
        {
            std::ifstream ifs(duplex_gguf, std::ios::binary);
            const size_t doff = gguf_get_data_offset(gctx);
            auto rf = [&](const std::string & nm) { return read_gguf_f32(ifs, doff, gctx, meta, nm); };

            impl_->tk_text_proj_w = rf("tk.text_proj.w");
            impl_->tk_text_proj_b = rf("tk.text_proj.b");
            impl_->tk_eos_head_w  = rf("tk.eos_head.w");
            impl_->tk_read_head_w = rf("tk.read_head.w");
            impl_->tk_read_head_b = rf("tk.read_head.b");
            impl_->tk_codec_bos   = rf("tk.codec_bos");
            impl_->tk_prefix      = rf("tk.prefix");
            impl_->tk_tts_eos     = rf("tk.tts_eos");
            impl_->tk_tts_pad     = rf("tk.tts_pad");

            for (int g = 0; g < 16; ++g) {
                const std::string nm = "tk.cb_emb." + std::to_string(g);
                const int64_t tid = gguf_find_tensor(gctx, nm.c_str());
                ggml_tensor * tm = ggml_get_tensor(meta, nm.c_str());
                if (tid >= 0 && tm) {
                    auto & tb = impl_->tk_cb_embs[static_cast<size_t>(g)];
                    tb.dim  = static_cast<int>(tm->ne[0]);
                    tb.rows = static_cast<int>(tm->ne[1]);
                    tb.data.resize(static_cast<size_t>(tb.rows) * static_cast<size_t>(tb.dim));
                    const size_t off = doff + gguf_get_tensor_offset(gctx, tid);
                    ifs.seekg(static_cast<std::streamoff>(off));
                    if (tm->type == GGML_TYPE_F16) {
                        ifs.read(reinterpret_cast<char *>(tb.data.data()), static_cast<std::streamsize>(tb.data.size() * sizeof(ggml_fp16_t)));
                    } else {
                        auto f = rf(nm);
                        for (size_t i = 0; i < f.size(); ++i) tb.data[i] = ggml_fp32_to_fp16(f[i]);
                    }
                }
            }

            // StateHead (tiny lookup tables on CPU, all matrices on backend inside tk_wctx)
            auto & sh = impl_->state_head;
            auto opt_t = [&](const std::string & nm) { return ggml_get_tensor(impl_->tk_wctx, nm.c_str()); };
            sh.d             = static_cast<int>(get_u32_kv(gctx, "edgein_state.head_width", 256));
            sh.n_layers      = static_cast<int>(get_u32_kv(gctx, "edgein_state.head_layers", 2));
            sh.n_heads       = static_cast<int>(get_u32_kv(gctx, "edgein_state.head_heads", 4));
            sh.n_out         = static_cast<int>(get_u32_kv(gctx, "edgein_state.head_outputs", 8));
            sh.since_playing = static_cast<int>(get_u32_kv(gctx, "edgein_state.since_playing", 51));
            sh.cls = rf("sh.cls"); sh.pos = rf("sh.pos");
            sh.flag_w = rf("sh.flag.w"); sh.since_w = rf("sh.since.w"); sh.since_bc_w = rf("sh.since_bc.w");
            sh.inp_ln_w  = opt_t("sh.inp_ln.w");  sh.inp_ln_b  = opt_t("sh.inp_ln.b");
            sh.inp_lin_w = opt_t("sh.inp_lin.w"); sh.inp_lin_b = opt_t("sh.inp_lin.b");
            sh.out_ln_w  = opt_t("sh.out_ln.w");  sh.out_ln_b  = opt_t("sh.out_ln.b");
            sh.out_lin_w = opt_t("sh.out_lin.w"); sh.out_lin_b = opt_t("sh.out_lin.b");
            sh.layers.resize(static_cast<size_t>(sh.n_layers));
            bool sh_ok = !sh.cls.empty() && sh.inp_lin_w && sh.out_lin_w;
            for (int l = 0; l < sh.n_layers; ++l) {
                auto & ly = sh.layers[static_cast<size_t>(l)];
                const std::string p = "sh.l" + std::to_string(l) + ".";
                ly.norm1_w = opt_t(p + "norm1.w"); ly.norm1_b = opt_t(p + "norm1.b");
                ly.norm2_w = opt_t(p + "norm2.w"); ly.norm2_b = opt_t(p + "norm2.b");
                ly.qkv_w = opt_t(p + "qkv.w"); ly.qkv_b = opt_t(p + "qkv.b");
                ly.out_w = opt_t(p + "out.w"); ly.out_b = opt_t(p + "out.b");
                ly.fc1_w = opt_t(p + "fc1.w"); ly.fc1_b = opt_t(p + "fc1.b");
                ly.fc2_w = opt_t(p + "fc2.w"); ly.fc2_b = opt_t(p + "fc2.b");
                sh_ok = sh_ok && ly.qkv_w && ly.out_w && ly.fc1_w && ly.fc2_w;
            }
            sh.loaded = sh_ok;

            // DecisionHead
            auto & dh = impl_->decision_head;
            dh.layers         = get_i32_arr_kv(gctx, "edgein_decision.layers", {8, 10, 12});
            dh.projection     = static_cast<int>(get_u32_kv(gctx, "edgein_decision.projection", 24));
            dh.hidden         = static_cast<int>(get_u32_kv(gctx, "edgein_decision.hidden", 48));
            dh.silence_cap    = static_cast<int>(get_u32_kv(gctx, "edgein_decision.silence_cap", 80));
            dh.playback_cap   = static_cast<int>(get_u32_kv(gctx, "edgein_decision.playback_cap", 50));
            dh.minimum_answer = get_f32_kv(gctx, "edgein_decision.minimum_answer", 0.548f);
            for (int i = 0; i < 6; ++i) {
                dh.proj_w[static_cast<size_t>(i)] = rf("dh.projections." + std::to_string(i) + ".w");
                dh.proj_b[static_cast<size_t>(i)] = rf("dh.projections." + std::to_string(i) + ".b");
            }
            dh.mixer0_w    = rf("dh.mixer.0.w");
            dh.mixer0_b    = rf("dh.mixer.0.b");
            dh.mixer2_w    = rf("dh.mixer.2.w");
            dh.mixer2_b    = rf("dh.mixer.2.b");
            dh.temperature = rf("dh.temperature");
            dh.loaded      = !dh.mixer2_w.empty() && !dh.proj_w[0].empty();
        }
        gguf_free(gctx);
        ggml_free(meta);
        impl_->tk_loaded = true;
    }

    // 4. Optional 12.5 Hz Codec Decoder GGUF (shares backend + allocr with zero duplicate context!)
    if (!decoder_gguf.empty()) {
        Qwen3TtsLoadOptions dopts;
        dopts.use_vulkan     = opts.use_vulkan;
        dopts.gpu_device     = opts.gpu_device;
        dopts.cpu_threads    = opts.cpu_threads;
        dopts.shared_backend = impl_->backend;
        dopts.shared_allocr  = impl_->shared_allocr;
        if (!impl_->decoder.load(decoder_gguf, dopts, err)) {
            impl_->reset();
            return false;
        }
        impl_->total_wbytes += impl_->decoder.weight_bytes();
    }

    return true;
}

std::vector<float> EdgeInOmniModel::encode_audio(std::span<const float> pcm_16k,
                                                 int &                  out_tokens,
                                                 double *               enc_ms_out) const {
    out_tokens = 0;
    if (!has_audio_encoder() || pcm_16k.empty()) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t0 = std::chrono::steady_clock::now();
    // Pad by 3*hop (matching EdgeIn extract_audio) so final frame has full STFT window
    std::vector<float> padded(pcm_16k.begin(), pcm_16k.end());
    padded.resize(padded.size() + 480u, 0.0f);
    int n_mel = 0;
    auto mel = extract_running_whisper_mel(padded, n_mel);
    const int target_mel = static_cast<int>((pcm_16k.size() + 159u) / 160u);
    if (n_mel > target_mel && target_mel > 0) {
        std::vector<float> trimmed(128u * static_cast<size_t>(target_mel));
        for (int m = 0; m < 128; ++m) {
            std::memcpy(trimmed.data() + static_cast<size_t>(m * target_mel),
                        mel.data() + static_cast<size_t>(m * n_mel),
                        static_cast<size_t>(target_mel) * sizeof(float));
        }
        mel.swap(trimmed);
        n_mel = target_mel;
    }
    const int win_toks = 13 * std::max(1, impl_->aud_n_window_infer / 100); // 104
    auto vecs = impl_->run_audio_encoder_locked(mel.data(), n_mel, 100, win_toks, out_tokens);
    const auto t1 = std::chrono::steady_clock::now();
    if (enc_ms_out) *enc_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return vecs;
}

EdgeInStateReading EdgeInOmniModel::classify_duplex_state(std::span<const float> pcm_16k,
                                                          bool                   assistant_playing,
                                                          int                    since_stop_frames,
                                                          int                    since_bc_frames) const {
    EdgeInStateReading reading;
    if (!is_loaded() || !has_audio_encoder() || !impl_->state_head.loaded) return reading;
    std::lock_guard<std::mutex> lk(impl_->mu);

    // Exact 24 x 160 ms = 3.84 s (61,440 samples) window, left-zero-padded if shorter, right-cropped if longer.
    constexpr size_t kWinSamples = 24u * 2560u; // 61440
    std::vector<float> win(kWinSamples + 480u, 0.0f);
    if (pcm_16k.size() >= kWinSamples) {
        std::memcpy(win.data(), pcm_16k.data() + (pcm_16k.size() - kWinSamples), kWinSamples * sizeof(float));
    } else if (!pcm_16k.empty()) {
        std::memcpy(win.data() + (kWinSamples - pcm_16k.size()), pcm_16k.data(), pcm_16k.size() * sizeof(float));
    }

    const auto t0 = std::chrono::steady_clock::now();
    int n_mel = 0;
    auto mel_raw = extract_running_whisper_mel(win, n_mel);
    constexpr int kTargetMel = 384; // 61440 / 160
    std::vector<float> mel(128u * kTargetMel, 0.0f);
    const int copy_f = std::min(n_mel, kTargetMel);
    for (int m = 0; m < 128; ++m) {
        std::memcpy(mel.data() + static_cast<size_t>(m * kTargetMel),
                    mel_raw.data() + static_cast<size_t>(m * n_mel),
                    static_cast<size_t>(copy_f) * sizeof(float));
    }

    int n_aud = 0;
    auto aud_vecs = impl_->run_audio_encoder_locked(mel.data(), kTargetMel, 48, 48, n_aud);
    const auto t1 = std::chrono::steady_clock::now();
    reading.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (n_aud != 48) return reading;

    // Build exact state_prefix_ids + 48 x <|audio_pad|>: <|im_start|>user\n<|audio_start|> + 48 pads
    std::vector<int32_t> ids = impl_->tokenizer.encode("<|im_start|>user\n<|audio_start|>");
    const size_t pad_start = ids.size();
    ids.resize(pad_start + 48u, impl_->audio_pad_id);
    auto embeds = impl_->embed_tokens_host(ids);
    std::memcpy(embeds.data() + pad_start * static_cast<size_t>(impl_->lm_hidden),
                aud_vecs.data(), aud_vecs.size() * sizeof(float));

    // Early-exit 8-layer Thinker pass (+ lm.norm)
    impl_->lm_state8.reset();
    std::vector<float> h8_all;
    Impl::ThinkerTaps taps;
    taps.all_positions = true;
    taps.h8 = &h8_all;
    if (!impl_->run_thinker_step_locked(impl_->lm_state8, embeds.data(), static_cast<int>(ids.size()),
                                        8, false, nullptr, &taps)) {
        return reading;
    }
    const auto t2 = std::chrono::steady_clock::now();
    reading.llm8_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    const float * last48 = h8_all.data() + pad_start * static_cast<size_t>(impl_->lm_hidden);
    impl_->run_state_head_locked(last48, assistant_playing, since_stop_frames, since_bc_frames, reading);
    const auto t3 = std::chrono::steady_clock::now();
    reading.head_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return reading;
}

EdgeInDecisionResult EdgeInOmniModel::evaluate_duplex_decision(std::span<const float>     pcm_16k,
                                                               const EdgeInStateReading & acoustic,
                                                               bool                       assistant_playing,
                                                               int                        silence_frames,
                                                               int                        since_play_frames) const {
    if (!is_loaded() || !has_audio_encoder() || !impl_->decision_head.loaded || pcm_16k.empty()) return {};
    int n_aud = 0;
    auto aud_vecs = encode_audio(pcm_16k, n_aud);
    if (n_aud <= 0) return {};

    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<int32_t> prefix = impl_->tokenizer.encode("<|im_start|>user\n<|audio_start|>");
    std::vector<int32_t> suffix = impl_->tokenizer.encode("<|audio_end|>\n" + impl_->qa_prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    const size_t first_pad = prefix.size();
    const size_t last_pad  = first_pad + static_cast<size_t>(n_aud - 1);
    std::vector<int32_t> ids = prefix;
    ids.insert(ids.end(), static_cast<size_t>(n_aud), impl_->audio_pad_id);
    ids.insert(ids.end(), suffix.begin(), suffix.end());

    auto embeds = impl_->embed_tokens_host(ids);
    std::memcpy(embeds.data() + first_pad * static_cast<size_t>(impl_->lm_hidden),
                aud_vecs.data(), aud_vecs.size() * sizeof(float));

    impl_->lm_state.reset();
    std::vector<float> h8, h10, h12;
    Impl::ThinkerTaps taps;
    taps.all_positions = true;
    taps.h8 = &h8; taps.h10 = &h10; taps.h12 = &h12;
    if (!impl_->run_thinker_step_locked(impl_->lm_state, embeds.data(), static_cast<int>(ids.size()),
                                        13, false, nullptr, &taps)) {
        return {};
    }
    const size_t D = static_cast<size_t>(impl_->lm_hidden);
    const size_t suf_idx = ids.size() - 1u;
    auto slice = [&](const std::vector<float> & buf, size_t pos) {
        return std::vector<float>(buf.begin() + static_cast<ptrdiff_t>(pos * D),
                                  buf.begin() + static_cast<ptrdiff_t>((pos + 1u) * D));
    };
    std::array<std::vector<float>, 3> suf_l = {slice(h8, suf_idx),  slice(h10, suf_idx),  slice(h12, suf_idx)};
    std::array<std::vector<float>, 3> lst_l = {slice(h8, last_pad), slice(h10, last_pad), slice(h12, last_pad)};
    std::array<std::vector<float>, 3> fst_l = {slice(h8, first_pad), slice(h10, first_pad), slice(h12, first_pad)};

    return impl_->decision_head.evaluate(suf_l, lst_l, fst_l, acoustic, assistant_playing, silence_frames, since_play_frames);
}

std::vector<float> EdgeInOmniModel::synthesize_from_features(const std::vector<float> & features_6144,
                                                             int                        n_tokens,
                                                             const EdgeInGenOptions &   opts,
                                                             double *                   talker_ms_out,
                                                             double *                   rp_ms_out,
                                                             double *                   codec_ms_out,
                                                             double *                   ttfa_ms_out,
                                                             int *                      frames_out,
                                                             const std::function<bool(std::span<const float>, bool)> & on_chunk) const {
    if (!has_talker() || !has_decoder() || n_tokens <= 0) return {};
    std::lock_guard<std::mutex> lk(impl_->mu);
    const auto t_start = std::chrono::steady_clock::now();

    const int H = impl_->tk_hidden; // 1024
    const int W = impl_->tk_feat_w; // 6144
    std::mt19937 rng(opts.seed);

    // Pre-project all n_tokens feature rows [6144] -> [1024] on CPU
    std::vector<float> proj_feats(static_cast<size_t>(n_tokens) * static_cast<size_t>(H));
    for (int t = 0; t < n_tokens; ++t) {
        linear_cpu(features_6144.data() + static_cast<size_t>(t) * static_cast<size_t>(W),
                   impl_->tk_text_proj_w.data(), impl_->tk_text_proj_b.data(),
                   proj_feats.data() + static_cast<size_t>(t) * static_cast<size_t>(H), W, H);
    }

    if (!impl_->dec_stream || !impl_->dec_stream->is_valid()) {
        impl_->dec_stream = impl_->decoder.create_stream();
    }
    if (impl_->dec_stream) impl_->dec_stream->reset();

    // Build Talker step-0 prefill: prefix [9, 1024] + (codec_bos + proj_feats[0]) [1, 1024]
    const int prefix_len = static_cast<int>(impl_->tk_prefix.size()) / H; // 9
    std::vector<float> prefill(static_cast<size_t>(prefix_len + 1) * static_cast<size_t>(H));
    std::memcpy(prefill.data(), impl_->tk_prefix.data(), impl_->tk_prefix.size() * sizeof(float));
    for (int i = 0; i < H; ++i) {
        prefill[static_cast<size_t>(prefix_len * H + i)] = impl_->tk_codec_bos[static_cast<size_t>(i)] + proj_feats[static_cast<size_t>(i)];
    }

    int  read_idx          = 1; // consumed feat[0]
    bool read_next         = true;
    bool text_end_consumed = false;
    int  tk_pos            = 0;
    const int max_frames   = std::min(std::max(1, opts.talker_max_frames), Impl::kMaxTkSeq - prefix_len - 2);
    const int chunk_f      = std::max(1, opts.stream_chunk_f);

    std::vector<float> last_h, q0_logits;
    std::vector<float> step_in(static_cast<size_t>(H));
    std::vector<int32_t> pending_codes;
    std::vector<float> full_audio;
    std::unordered_set<int32_t> seen_q0;
    double talker_ms = 0.0, rp_ms = 0.0, codec_ms = 0.0, ttfa_ms = 0.0;
    int total_frames = 0;
    bool aborted = false;

    for (int f = 0; f < max_frames; ++f) {
        const auto tt0 = std::chrono::steady_clock::now();
        bool ok = false;
        if (f == 0) {
            ok = impl_->run_talker_step_locked(prefill.data(), prefix_len + 1, 0, last_h, q0_logits);
            tk_pos = prefix_len + 1;
        } else {
            ok = impl_->run_talker_step_locked(step_in.data(), 1, tk_pos, last_h, q0_logits);
            ++tk_pos;
        }
        talker_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        if (!ok) break;

        // read_head decision (matches SpeechStream::advance_talker)
        float read_logit = impl_->tk_read_head_b.empty() ? 0.0f : impl_->tk_read_head_b[0];
        for (int i = 0; i < H; ++i) read_logit += impl_->tk_read_head_w[static_cast<size_t>(i)] * last_h[static_cast<size_t>(i)];
        const float read_p = sigmoid_f(read_logit);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        read_next = (u01(rng) < read_p);

        // Compute EOS logit and concatenate [2048 + 1]
        float eos_logit = 0.0f;
        for (int i = 0; i < H; ++i) eos_logit += impl_->tk_eos_head_w[static_cast<size_t>(i)] * last_h[static_cast<size_t>(i)];
        q0_logits.push_back(text_end_consumed ? eos_logit : -INFINITY);

        if (impl_->tk_rep_pen != 1.0f && !seen_q0.empty()) {
            for (int32_t sc : seen_q0) {
                float & v = q0_logits[static_cast<size_t>(sc)];
                v = (v < 0.0f) ? (v * impl_->tk_rep_pen) : (v / impl_->tk_rep_pen);
            }
        }
        const int32_t q0 = sample_logits(q0_logits.data(), impl_->tk_cb_size + 1, impl_->tk_temp, impl_->tk_top_k, rng);
        if (q0 == impl_->tk_cb_size) break; // EOS!
        seen_q0.insert(q0);

        // 5-group parallel ResidualPredictor (2L Qwen3)
        int32_t frame_codes[16] = {};
        const auto tr0 = std::chrono::steady_clock::now();
        if (!impl_->run_residual_predictor_locked(last_h.data(), q0, frame_codes, rng)) break;
        rp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

        pending_codes.insert(pending_codes.end(), frame_codes, frame_codes + 16);
        ++total_frames;

        // Zero-recompute stateful 12.5 Hz CodecStream emit!
        if (static_cast<int>(pending_codes.size()) / 16 >= chunk_f && impl_->dec_stream && impl_->dec_stream->is_valid()) {
            double cms = 0.0;
            auto pcm = impl_->decoder.decode_stream(*impl_->dec_stream, pending_codes.data(),
                                                    static_cast<int>(pending_codes.size()) / 16, &cms);
            codec_ms += cms;
            pending_codes.clear();
            if (!pcm.empty()) {
                if (ttfa_ms <= 0.0) {
                    ttfa_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                }
                full_audio.insert(full_audio.end(), pcm.begin(), pcm.end());
                if (on_chunk && !on_chunk(pcm, false)) { aborted = true; break; }
            }
        }

        // Prepare next Talker input: sum(codec_history_embeddings[0..15]) + next text embedding / tts_pad / tts_eos
        std::fill(step_in.begin(), step_in.end(), 0.0f);
        for (int g = 0; g < 16; ++g) impl_->tk_cb_embs[static_cast<size_t>(g)].add_row_to(frame_codes[g], step_in.data());
        const float * text_vec = impl_->tk_tts_pad.data();
        if (!text_end_consumed && read_next) {
            if (read_idx < n_tokens) {
                text_vec = proj_feats.data() + static_cast<size_t>(read_idx) * static_cast<size_t>(H);
                ++read_idx;
            } else {
                text_vec = impl_->tk_tts_eos.data();
                text_end_consumed = true;
            }
        }
        for (int i = 0; i < H; ++i) step_in[static_cast<size_t>(i)] += text_vec[i];
    }

    if (!aborted && !pending_codes.empty() && impl_->dec_stream && impl_->dec_stream->is_valid()) {
        double cms = 0.0;
        auto pcm = impl_->decoder.decode_stream(*impl_->dec_stream, pending_codes.data(),
                                                static_cast<int>(pending_codes.size()) / 16, &cms);
        codec_ms += cms;
        if (!pcm.empty()) {
            if (ttfa_ms <= 0.0) {
                ttfa_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            }
            full_audio.insert(full_audio.end(), pcm.begin(), pcm.end());
            if (on_chunk) (void) on_chunk(pcm, true);
        } else if (on_chunk) {
            (void) on_chunk({}, true);
        }
    } else if (!aborted && on_chunk) {
        (void) on_chunk({}, true);
    }

    if (talker_ms_out) *talker_ms_out = talker_ms;
    if (rp_ms_out)     *rp_ms_out     = rp_ms;
    if (codec_ms_out)  *codec_ms_out  = codec_ms;
    if (ttfa_ms_out)   *ttfa_ms_out   = ttfa_ms;
    if (frames_out)    *frames_out    = total_frames;
    return full_audio;
}

EdgeInGenResult EdgeInOmniModel::generate_text(const std::string &    user_text,
                                               const EdgeInGenOptions & opts,
                                               const std::function<bool(std::span<const float>, bool)> & on_audio_chunk) {
    EdgeInGenResult res;
    if (!is_loaded()) return res;
    const auto t0 = std::chrono::steady_clock::now();

    std::string prompt;
    if (!opts.system_prompt.empty()) {
        prompt += "<|im_start|>system\n" + opts.system_prompt + "<|im_end|>\n";
    }
    prompt += "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    auto ids = impl_->tokenizer.encode(prompt);
    if (ids.empty()) return res;

    std::vector<float> talker_feats;
    std::vector<float> prompt_embeds;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        prompt_embeds = impl_->embed_tokens_host(ids);
        impl_->lm_state.reset();
        std::vector<float> logits;
        const auto tp0 = std::chrono::steady_clock::now();
        if (!impl_->run_thinker_step_locked(impl_->lm_state, prompt_embeds.data(), static_cast<int>(ids.size()),
                                            impl_->lm_layers, true, &logits, nullptr)) {
            return res;
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        std::mt19937 rng(opts.seed);
        const auto td0 = std::chrono::steady_clock::now();
        std::vector<float> next_emb(static_cast<size_t>(impl_->lm_hidden));
        const bool collect_feats = opts.synthesize_speech && has_talker() && has_decoder();

        for (int step = 0; step < opts.max_new_tokens; ++step) {
            const int32_t tok = sample_logits(logits.data(), impl_->lm_vocab, opts.temperature, opts.top_k, rng);
            if (tok == 248046 || tok == 248044) break; // <|im_end|> or <|endoftext|>
            res.token_ids.push_back(tok);

            impl_->lm_embed_host.lookup_f32(tok, next_emb.data());
            std::vector<float> h0, h16, h24;
            Impl::ThinkerTaps taps;
            if (collect_feats) { taps.h0 = &h0; taps.h16 = &h16; taps.h24 = &h24; }
            if (!impl_->run_thinker_step_locked(impl_->lm_state, next_emb.data(), 1, impl_->lm_layers,
                                                true, &logits, collect_feats ? &taps : nullptr)) {
                break;
            }
            if (collect_feats && h0.size() == static_cast<size_t>(impl_->lm_hidden) &&
                h16.size() == h0.size() && h24.size() == h0.size()) {
                rms_normalize_inplace(h0.data(),  impl_->lm_hidden, 1e-6f);
                rms_normalize_inplace(h16.data(), impl_->lm_hidden, 1e-6f);
                rms_normalize_inplace(h24.data(), impl_->lm_hidden, 1e-6f);
                talker_feats.insert(talker_feats.end(), h0.begin(), h0.end());
                talker_feats.insert(talker_feats.end(), h16.begin(), h16.end());
                talker_feats.insert(talker_feats.end(), h24.begin(), h24.end());
            }
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        res.text = impl_->tokenizer.decode_utf8(res.token_ids, true);
        if (collect_feats && opts.normalize_spoken_text && needs_english_spoken_normalization(res.text)) {
            const std::string spoken = TextNormalizer::normalize(res.text, "en");
            if (!spoken.empty() && spoken != res.text) {
                std::vector<float> norm_feats;
                if (impl_->extract_spoken_features_locked(prompt_embeds, static_cast<int>(ids.size()), spoken, norm_feats)) {
                    talker_feats.swap(norm_feats);
                }
            }
        }
    }

    if (opts.synthesize_speech && !talker_feats.empty() && has_talker() && has_decoder()) {
        const int n_feat = static_cast<int>(talker_feats.size()) / impl_->tk_feat_w;
        res.audio = synthesize_from_features(talker_feats, n_feat, opts,
                                             &res.talker_ms, &res.rp_ms, &res.codec_ms,
                                             &res.ttfa_ms, &res.n_audio_frames, on_audio_chunk);
    }
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

EdgeInGenResult EdgeInOmniModel::generate_from_audio(std::span<const float> pcm_16k,
                                                     const std::string &    user_prompt,
                                                     const EdgeInGenOptions & opts,
                                                     const std::function<bool(std::span<const float>, bool)> & on_audio_chunk) {
    EdgeInGenResult res;
    if (!is_loaded() || !has_audio_encoder() || pcm_16k.empty()) return res;
    const auto t0 = std::chrono::steady_clock::now();

    int n_aud = 0;
    auto aud_vecs = encode_audio(pcm_16k, n_aud, &res.audio_enc_ms);
    if (n_aud <= 0) return res;

    std::string prefix_str;
    if (!opts.system_prompt.empty()) {
        prefix_str += "<|im_start|>system\n" + opts.system_prompt + "<|im_end|>\n";
    }
    prefix_str += "<|im_start|>user\n<|audio_start|>";
    const std::string q = user_prompt.empty() ? impl_->qa_prompt : user_prompt;
    const std::string suffix_str = "<|audio_end|>\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    auto prefix_ids = impl_->tokenizer.encode(prefix_str);
    auto suffix_ids = impl_->tokenizer.encode(suffix_str);
    const size_t pad_start = prefix_ids.size();
    std::vector<int32_t> ids = prefix_ids;
    ids.insert(ids.end(), static_cast<size_t>(n_aud), impl_->audio_pad_id);
    ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());

    std::vector<float> talker_feats;
    std::vector<float> prompt_embeds;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        prompt_embeds = impl_->embed_tokens_host(ids);
        std::memcpy(prompt_embeds.data() + pad_start * static_cast<size_t>(impl_->lm_hidden),
                    aud_vecs.data(), aud_vecs.size() * sizeof(float));

        impl_->lm_state.reset();
        std::vector<float> logits;
        const auto tp0 = std::chrono::steady_clock::now();
        if (!impl_->run_thinker_step_locked(impl_->lm_state, prompt_embeds.data(), static_cast<int>(ids.size()),
                                            impl_->lm_layers, true, &logits, nullptr)) {
            return res;
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        std::mt19937 rng(opts.seed);
        const auto td0 = std::chrono::steady_clock::now();
        std::vector<float> next_emb(static_cast<size_t>(impl_->lm_hidden));
        const bool collect_feats = opts.synthesize_speech && has_talker() && has_decoder();

        for (int step = 0; step < opts.max_new_tokens; ++step) {
            const int32_t tok = sample_logits(logits.data(), impl_->lm_vocab, opts.temperature, opts.top_k, rng);
            if (tok == 248046 || tok == 248044) break;
            res.token_ids.push_back(tok);

            impl_->lm_embed_host.lookup_f32(tok, next_emb.data());
            std::vector<float> h0, h16, h24;
            Impl::ThinkerTaps taps;
            if (collect_feats) { taps.h0 = &h0; taps.h16 = &h16; taps.h24 = &h24; }
            if (!impl_->run_thinker_step_locked(impl_->lm_state, next_emb.data(), 1, impl_->lm_layers,
                                                true, &logits, collect_feats ? &taps : nullptr)) {
                break;
            }
            if (collect_feats && h0.size() == static_cast<size_t>(impl_->lm_hidden) &&
                h16.size() == h0.size() && h24.size() == h0.size()) {
                rms_normalize_inplace(h0.data(),  impl_->lm_hidden, 1e-6f);
                rms_normalize_inplace(h16.data(), impl_->lm_hidden, 1e-6f);
                rms_normalize_inplace(h24.data(), impl_->lm_hidden, 1e-6f);
                talker_feats.insert(talker_feats.end(), h0.begin(), h0.end());
                talker_feats.insert(talker_feats.end(), h16.begin(), h16.end());
                talker_feats.insert(talker_feats.end(), h24.begin(), h24.end());
            }
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        res.text = impl_->tokenizer.decode_utf8(res.token_ids, true);
        if (collect_feats && opts.normalize_spoken_text && needs_english_spoken_normalization(res.text)) {
            const std::string spoken = TextNormalizer::normalize(res.text, "en");
            if (!spoken.empty() && spoken != res.text) {
                std::vector<float> norm_feats;
                if (impl_->extract_spoken_features_locked(prompt_embeds, static_cast<int>(ids.size()), spoken, norm_feats)) {
                    talker_feats.swap(norm_feats);
                }
            }
        }
    }

    if (opts.synthesize_speech && !talker_feats.empty() && has_talker() && has_decoder()) {
        const int n_feat = static_cast<int>(talker_feats.size()) / impl_->tk_feat_w;
        res.audio = synthesize_from_features(talker_feats, n_feat, opts,
                                             &res.talker_ms, &res.rp_ms, &res.codec_ms,
                                             &res.ttfa_ms, &res.n_audio_frames, on_audio_chunk);
    }
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

EdgeInGenResult EdgeInOmniModel::speak_text(const std::string &    assistant_text,
                                            const EdgeInGenOptions & opts,
                                            const std::function<bool(std::span<const float>, bool)> & on_audio_chunk) const {
    EdgeInGenResult res;
    res.text = assistant_text;
    if (!is_loaded() || !has_talker() || !has_decoder() || assistant_text.empty()) return res;
    const auto t0 = std::chrono::steady_clock::now();

    std::string spoken = assistant_text;
    if (opts.normalize_spoken_text && needs_english_spoken_normalization(spoken)) {
        const std::string norm = TextNormalizer::normalize(spoken, "en");
        if (!norm.empty()) spoken = norm;
    }

    const std::string prefix_str = "<|im_start|>user\nSpeak naturally.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    auto prefix_ids = impl_->tokenizer.encode(prefix_str);
    std::vector<float> feats;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        const auto tp0 = std::chrono::steady_clock::now();
        auto p_emb = impl_->embed_tokens_host(prefix_ids);
        if (!impl_->extract_spoken_features_locked(p_emb, static_cast<int>(prefix_ids.size()), spoken, feats)) {
            return res;
        }
        res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    }

    const int n_feat = static_cast<int>(feats.size()) / impl_->tk_feat_w;
    res.audio = synthesize_from_features(feats, n_feat, opts,
                                         &res.talker_ms, &res.rp_ms, &res.codec_ms,
                                         &res.ttfa_ms, &res.n_audio_frames, on_audio_chunk);
    res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace llama_voice
