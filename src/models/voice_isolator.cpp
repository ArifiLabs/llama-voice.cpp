#include "llama_voice/voice_isolator.hpp"
#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/stft_blend.hpp"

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
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Branchless, AVX2/AVX-512 auto-vectorizable expf for x <= 0 (max rel err < 3e-7 on [-80, 0]).
inline float fast_exp_neg(float x) {
    x = x < -80.0f ? -80.0f : (x > 0.0f ? 0.0f : x);
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi  = 0.693145751953125f;
    constexpr float kLn2Lo  = 1.4286067653301870e-6f;
    const int32_t ki = static_cast<int32_t>(x * kInvLn2 - 0.5f);
    const float   kf = static_cast<float>(ki);
    const float   r  = (x - kf * kLn2Hi) - kf * kLn2Lo;
    const float   p  = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    const uint32_t bits = static_cast<uint32_t>(ki + 127) << 23;
    float pow2k = 0.0f;
    std::memcpy(&pow2k, &bits, sizeof(float));
    return p * pow2k;
}

inline float silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + fast_exp_neg(-x));
    }
    const float ex = fast_exp_neg(x);
    return x * ex / (1.0f + ex);
}

// Compute exact band_edges matching Inworld VoiceIsolatorConfig.band_edges()
std::vector<std::pair<int, int>> compute_band_edges(int sample_rate, int n_fft) {
    static constexpr int kPlan[5][2] = {
        {100, 1000}, {250, 4000}, {500, 8000}, {1000, 16000}, {2000, 24000}
    };
    const int    n_bins     = n_fft / 2 + 1;
    const double hz_per_bin = static_cast<double>(sample_rate) / static_cast<double>(n_fft);
    std::vector<std::pair<int, int>> edges;
    int start = 0;
    for (int i = 0; i < 5; ++i) {
        const int width = std::max(1, static_cast<int>(std::lround(kPlan[i][0] / hz_per_bin)));
        const int upto  = std::min(n_bins, static_cast<int>(std::lround(kPlan[i][1] / hz_per_bin)));
        while (start < upto) {
            const int end = std::min(start + width, upto);
            edges.push_back({start, end});
            start = end;
        }
    }
    if (start < n_bins) {
        edges.push_back({start, n_bins});
    }
    return edges;
}

// Iterative radix-2 FFT / IFFT (power-of-2 N=2048)
struct Radix2Fft {
    int n = 0;
    std::vector<int>   bitrev;
    std::vector<float> cos_fwd;
    std::vector<float> sin_fwd;
    std::vector<float> hann;

    void init(int n_fft) {
        n = n_fft;
        int log2n = 0;
        while ((1 << log2n) < n) ++log2n;
        bitrev.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < log2n; ++b) {
                r = (r << 1) | ((i >> b) & 1);
            }
            bitrev[static_cast<size_t>(i)] = r;
        }
        cos_fwd.resize(static_cast<size_t>(n / 2));
        sin_fwd.resize(static_cast<size_t>(n / 2));
        for (int k = 0; k < n / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
            cos_fwd[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            sin_fwd[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
        // Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
        hann.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            hann[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / n)));
        }
    }

    void transform(float * re, float * im, bool inverse) const {
        for (int i = 0; i < n; ++i) {
            const int j = bitrev[static_cast<size_t>(i)];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len >> 1;
            const int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    const int tw = j * step;
                    const float wr = cos_fwd[static_cast<size_t>(tw)];
                    const float wi = inverse ? -sin_fwd[static_cast<size_t>(tw)] : sin_fwd[static_cast<size_t>(tw)];
                    const int u = i + j;
                    const int v = u + half;
                    const float tr = wr * re[v] - wi * im[v];
                    const float ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
        if (inverse) {
            const float inv_n = 1.0f / static_cast<float>(n);
            for (int i = 0; i < n; ++i) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
};

struct BandEncoderHost {
    std::vector<float> ln_w, ln_b; // [2*Wb]
    std::vector<float> fc_w, fc_b; // [512, 2*Wb], [512]
};

struct BandHeadHost {
    std::vector<float> ln_w, ln_b; // [512]
    std::vector<float> fc1_b;      // [512] (fc1_w stacked on GPU!)
    std::vector<float> fc2_w, fc2_b; // [4*Wb, 512], [4*Wb]
};

struct TimeAttnWeights {
    ggml_tensor * norm1_w = nullptr, * norm1_b = nullptr;
    ggml_tensor * qkv_w   = nullptr, * qkv_b   = nullptr;
    ggml_tensor * proj_w  = nullptr, * proj_b  = nullptr;
    ggml_tensor * norm2_w = nullptr, * norm2_b = nullptr;
    ggml_tensor * ffn0_w  = nullptr, * ffn0_b  = nullptr;
    ggml_tensor * ffn3_w  = nullptr, * ffn3_b  = nullptr;
};

struct BandAttnWeights {
    ggml_tensor * norm1_w = nullptr, * norm1_b = nullptr;
    ggml_tensor * qkv_w   = nullptr, * qkv_b   = nullptr;
    ggml_tensor * proj_w  = nullptr, * proj_b  = nullptr;
    ggml_tensor * norm2_w = nullptr, * norm2_b = nullptr;
    ggml_tensor * ffn1_w  = nullptr, * ffn1_b  = nullptr;
    ggml_tensor * ffn2_w  = nullptr, * ffn2_b  = nullptr;
};

struct MambaDirWeights {
    ggml_tensor * in_proj_w  = nullptr; // [512, 2048]
    ggml_tensor * conv_w     = nullptr; // [4, 1024] (reshaped from [4, 1, 1024])
    ggml_tensor * conv_b     = nullptr; // [1024]
    ggml_tensor * x_proj_w   = nullptr; // [1024, 64]
    ggml_tensor * dt_proj_w  = nullptr; // [32, 1024]
    ggml_tensor * dt_proj_b  = nullptr; // [1024]
    ggml_tensor * out_proj_w = nullptr; // [1024, 512]
    std::vector<float> neg_A;           // [1024, 16] = -exp(A_log)
    std::vector<float> D;               // [1024]
};

struct BiMambaWeights {
    bool            causal = false;
    MambaDirWeights fwd;
    MambaDirWeights bwd;
    ggml_tensor *   out_proj_w = nullptr; // [512 or 1024, 512]
    ggml_tensor *   out_proj_b = nullptr; // [512]
    ggml_tensor *   norm_w     = nullptr; // [512]
    ggml_tensor *   norm_b     = nullptr; // [512]
};

struct BlockWeights {
    bool            is_mamba = false;
    TimeAttnWeights time_attn;
    BandAttnWeights band_attn;
    BiMambaWeights  time_mamba;
    BiMambaWeights  freq_mamba;
};

ggml_tensor * ln_3d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * n = ggml_norm(ctx, x, 1e-5f);
    n = ggml_mul(ctx, n, ggml_reshape_3d(ctx, w, w->ne[0], 1, 1));
    return ggml_add(ctx, n, ggml_reshape_3d(ctx, b, b->ne[0], 1, 1));
}

ggml_tensor * lin_3d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    // Flatten shared 2D weight projection [W, L, B] -> [W, L*B] so Vulkan uses full-width coopmat1 tiles!
    const int64_t ne0 = x->ne[0];
    const int64_t ne1 = x->ne[1];
    const int64_t ne2 = x->ne[2];
    ggml_tensor * x2 = (ne2 > 1 && ggml_is_contiguous(x)) ? ggml_reshape_2d(ctx, x, ne0, ne1 * ne2) : x;
    ggml_tensor * y  = ggml_mul_mat(ctx, w, x2);
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return (ne2 > 1 && ggml_is_contiguous(x)) ? ggml_reshape_3d(ctx, y, w->ne[1], ne1, ne2) : y;
}

bool should_convert_f16(const std::string & name, const ggml_tensor * t) {
    const char * env = std::getenv("GGML_ARIFI_ISOLATOR_F16");
    if (env && std::strcmp(env, "0") == 0) return false;
    if (t->type != GGML_TYPE_F32) return false;
    if (t->ne[0] < 32 || t->ne[1] < 32) return false;
    // Convert large transformer & mamba projection weights to F16; keep A_log, conv1d, norms, biases, encoders in F32
    if (name.find("blocks.") != std::string::npos) {
        if (name.find(".weight") != std::string::npos &&
            name.find("conv1d") == std::string::npos &&
            name.find("norm") == std::string::npos &&
            name.find("A_log") == std::string::npos) {
            return true;
        }
        if (name.find("in_proj_weight") != std::string::npos) return true;
    }
    return false;
}

#if defined(__AVX512F__)
inline __m512 fast_exp_neg_avx512(__m512 x) {
    const __m512 lo     = _mm512_set1_ps(-80.0f);
    const __m512 zero   = _mm512_setzero_ps();
    x = _mm512_min_ps(_mm512_max_ps(x, lo), zero);
    const __m512 invln2 = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.4286067653301870e-6f);
    const __m512 half   = _mm512_set1_ps(0.5f);
    const __m512i ki    = _mm512_cvttps_epi32(_mm512_sub_ps(_mm512_mul_ps(x, invln2), half));
    const __m512 kf     = _mm512_cvtepi32_ps(ki);
    const __m512 r      = _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, x));
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(0.008333334f), _mm512_set1_ps(0.041666668f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.16666667f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    const __m512i pow2i = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2i));
}
#elif defined(__AVX2__)
inline __m256 fast_exp_neg_avx2(__m256 x) {
    const __m256 lo     = _mm256_set1_ps(-80.0f);
    const __m256 zero   = _mm256_setzero_ps();
    x = _mm256_min_ps(_mm256_max_ps(x, lo), zero);
    const __m256 invln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.4286067653301870e-6f);
    const __m256 half   = _mm256_set1_ps(0.5f);
    const __m256i ki    = _mm256_cvttps_epi32(_mm256_sub_ps(_mm256_mul_ps(x, invln2), half));
    const __m256 kf     = _mm256_cvtepi32_ps(ki);
    const __m256 r      = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(kf, ln2_hi)), _mm256_mul_ps(kf, ln2_lo));
    __m256 p = _mm256_add_ps(_mm256_mul_ps(r, _mm256_set1_ps(0.008333334f)), _mm256_set1_ps(0.041666668f));
    p = _mm256_add_ps(_mm256_mul_ps(r, p), _mm256_set1_ps(0.16666667f));
    p = _mm256_add_ps(_mm256_mul_ps(r, p), _mm256_set1_ps(0.5f));
    p = _mm256_add_ps(_mm256_mul_ps(r, p), _mm256_set1_ps(1.0f));
    p = _mm256_add_ps(_mm256_mul_ps(r, p), _mm256_set1_ps(1.0f));
    const __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
}
#endif

// Multi-threaded SIMD Mamba-1 selective_scan:
// u, dt, z: [1024, L, B] (contiguous ne0=1024), xp: [64, L, B] (B_ssm at [32..47], C_ssm at [48..63])
// neg_A: [16, 1024] (row-major [c * 16 + s]), D: [1024] -> writes y [1024, L, B]
// If ssm_state is non-null ([B * 1024 * 16]), loads initial state from it and writes updated state back!
void run_mamba_scan_cpu(
    const float * u_data,
    const float * dt_data,
    const float * xp_data,
    const float * z_data,
    const float * neg_A,
    const float * D_vec,
    int           B,
    int           L,
    int           n_threads,
    float *       y_out,
    float *       ssm_state = nullptr) {
    constexpr int C = 1024;
    constexpr int S = 16;
    constexpr int XDIM = 64;

    const int n_workers = std::max(1, std::min(n_threads, B));
    auto worker = [&](int tid) {
        alignas(64) float h[C * S];
        for (int b = tid; b < B; b += n_workers) {
            if (ssm_state) {
                std::memcpy(h, ssm_state + static_cast<size_t>(b) * C * S, sizeof(h));
            } else {
                std::memset(h, 0, sizeof(h));
            }
            for (int t = 0; t < L; ++t) {
                const size_t idx_c = (static_cast<size_t>(b) * L + t) * C;
                const size_t idx_x = (static_cast<size_t>(b) * L + t) * XDIM;
                const float * ut  = u_data  + idx_c;
                const float * dtt = dt_data + idx_c;
                const float * zt  = z_data  + idx_c;
                const float * bt  = xp_data + idx_x + 32;
                const float * ct  = xp_data + idx_x + 48;
                float *       yt  = y_out   + idx_c;

#if defined(__AVX512F__)
                const __m512 v_b = _mm512_loadu_ps(bt);
                const __m512 v_c = _mm512_loadu_ps(ct);
                for (int c = 0; c < C; ++c) {
                    const float uc  = ut[c];
                    const float dtc = dtt[c];
                    const __m512 v_dt = _mm512_set1_ps(dtc);
                    const __m512 v_du = _mm512_set1_ps(dtc * uc);
                    const __m512 v_a  = _mm512_loadu_ps(neg_A + static_cast<size_t>(c) * S);
                    float * h_ptr     = h + static_cast<size_t>(c) * S;
                    const __m512 v_h0 = _mm512_load_ps(h_ptr);
                    const __m512 v_dec = fast_exp_neg_avx512(_mm512_mul_ps(v_dt, v_a));
                    const __m512 v_h1 = _mm512_fmadd_ps(v_dec, v_h0, _mm512_mul_ps(v_du, v_b));
                    _mm512_store_ps(h_ptr, v_h1);
                    const float acc = D_vec[c] * uc + _mm512_reduce_add_ps(_mm512_mul_ps(v_c, v_h1));
                    yt[c] = acc * silu_f32(zt[c]);
                }
#elif defined(__AVX2__)
                const __m256 v_b0 = _mm256_loadu_ps(bt);
                const __m256 v_b1 = _mm256_loadu_ps(bt + 8);
                const __m256 v_c0 = _mm256_loadu_ps(ct);
                const __m256 v_c1 = _mm256_loadu_ps(ct + 8);
                for (int c = 0; c < C; ++c) {
                    const float uc  = ut[c];
                    const float dtc = dtt[c];
                    const __m256 v_dt = _mm256_set1_ps(dtc);
                    const __m256 v_du = _mm256_set1_ps(dtc * uc);
                    const float * a_ptr = neg_A + static_cast<size_t>(c) * S;
                    float * h_ptr       = h + static_cast<size_t>(c) * S;
                    const __m256 d0 = fast_exp_neg_avx2(_mm256_mul_ps(v_dt, _mm256_loadu_ps(a_ptr)));
                    const __m256 d1 = fast_exp_neg_avx2(_mm256_mul_ps(v_dt, _mm256_loadu_ps(a_ptr + 8)));
                    const __m256 h0 = _mm256_add_ps(_mm256_mul_ps(d0, _mm256_loadu_ps(h_ptr)),     _mm256_mul_ps(v_du, v_b0));
                    const __m256 h1 = _mm256_add_ps(_mm256_mul_ps(d1, _mm256_loadu_ps(h_ptr + 8)), _mm256_mul_ps(v_du, v_b1));
                    _mm256_storeu_ps(h_ptr,     h0);
                    _mm256_storeu_ps(h_ptr + 8, h1);
                    const __m256 sum8 = _mm256_add_ps(_mm256_mul_ps(v_c0, h0), _mm256_mul_ps(v_c1, h1));
                    const __m128 lo4  = _mm256_castps256_ps128(sum8);
                    const __m128 hi4  = _mm256_extractf128_ps(sum8, 1);
                    const __m128 s4   = _mm_add_ps(lo4, hi4);
                    const __m128 s2   = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                    const __m128 s1   = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                    const float acc   = D_vec[c] * uc + _mm_cvtss_f32(s1);
                    yt[c] = acc * silu_f32(zt[c]);
                }
#else
                for (int c = 0; c < C; ++c) {
                    const float uc  = ut[c];
                    const float dtc = dtt[c];
                    const float du  = dtc * uc;
                    const float * __restrict a_row = neg_A + static_cast<size_t>(c) * S;
                    float * __restrict       h_row = h + static_cast<size_t>(c) * S;
                    float acc = D_vec[c] * uc;
                    for (int s = 0; s < S; ++s) {
                        const float decay = fast_exp_neg(dtc * a_row[s]);
                        const float hv    = decay * h_row[s] + du * bt[s];
                        h_row[s] = hv;
                        acc += ct[s] * hv;
                    }
                    yt[c] = acc * silu_f32(zt[c]);
                }
#endif
            }
            if (ssm_state) {
                std::memcpy(ssm_state + static_cast<size_t>(b) * C * S, h, sizeof(h));
            }
        }
    };

    if (n_workers == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_workers - 1));
        for (int t = 1; t < n_workers; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto & th : pool) th.join();
    }
}

} // namespace

struct AttnBlockCache {
    // [B * H] vectors, each storing T_hist * Dh fp16s (contiguous [Dh, T_hist] per (b,h))
    std::vector<std::vector<ggml_fp16_t>> k_bh;
    std::vector<std::vector<ggml_fp16_t>> v_bh;
    int t_hist = 0;

    void reset(int n_bh) {
        k_bh.assign(static_cast<size_t>(n_bh), {});
        v_bh.assign(static_cast<size_t>(n_bh), {});
        t_hist = 0;
    }
};

struct MambaBlockCache {
    std::vector<float> conv_hist; // [K-1, C, B] = [3, 1024, 46]
    std::vector<float> ssm_state; // [B, C, S]   = [46, 1024, 16]

    void reset(int K, int C, int B, int S) {
        conv_hist.assign(static_cast<size_t>(K - 1) * C * B, 0.0f);
        ssm_state.assign(static_cast<size_t>(B) * C * S, 0.0f);
    }
};

struct VoiceIsolatorModel::Impl {
    VoiceIsolatorConfig cfg;
    std::string         backend_name_str;
    int                 cpu_threads = 8;

    ggml_backend_t        backend           = nullptr;
    bool                  owns_backend      = true;
    ggml_context *        ctx_weights       = nullptr;
    ggml_backend_buffer_t buf_weights       = nullptr;
    ggml_gallocr_t        allocr_attn             = nullptr;
    ggml_gallocr_t        allocr_attn_stream_init = nullptr;
    ggml_gallocr_t        allocr_attn_stream_kv   = nullptr;
    ggml_gallocr_t        allocr_mamba_pre        = nullptr;
    ggml_gallocr_t        allocr_mamba_pre_stream = nullptr;
    ggml_gallocr_t        allocr_mamba_post       = nullptr;
    ggml_gallocr_t        allocr_dec              = nullptr;

    Radix2Fft                    fft;
    std::vector<float>           band_embedding;      // [46, 512]
    std::vector<float>           lookahead_embedding; // [3, 512]
    std::vector<BandEncoderHost> encoders;            // [46]
    std::vector<BlockWeights>    blocks;              // [7]

    std::vector<float>           dec_cond_scale;      // [512] = 1 + scale
    std::vector<float>           dec_cond_shift;      // [512] = shift
    ggml_tensor *                dec_head_w1_all = nullptr; // [512, 512, 46] F16/F32
    ggml_tensor *                dec_head_ln_w   = nullptr; // [512, 1, 46] F32
    ggml_tensor *                dec_head_ln_b   = nullptr; // [512, 1, 46] F32
    ggml_tensor *                dec_head_b1_all = nullptr; // [512, 1, 46] F32
    std::vector<BandHeadHost>    dec_heads;           // [46]

    // Precomputed 16k -> 48k & 48k -> 16k polyphase Hann-sinc kernels (exact match to HiggsCodecEncoder::resample_sinc)
    int                 up3_width   = 7;
    std::vector<double> up3_kernel;   // [3, 2*up3_width + 1]
    int                 down3_width = 19;
    std::vector<double> down3_kernel; // [2*down3_width + 3]

    // Persistent host scratch buffers (zero mmap/munmap page-fault churn!)
    std::vector<uint8_t>     ctx_buf;
    std::vector<float>       u_host, dt_host, xp_host, z_host;
    std::vector<float>       y_fwd_host, y_bwd_rev_host, y_bwd_host;
    std::vector<float>       x_rev_host, fbuf_host;
    std::vector<ggml_fp16_t> k_hist_flat, v_hist_flat, k_new_flat, v_new_flat;
    std::vector<float>       mask_f32_scratch;
    std::vector<ggml_fp16_t> mask_f16_scratch;

    // Causal incremental streaming state (16 kHz input)
    std::vector<AttnBlockCache>  s_attn_caches;  // indexed by block b
    std::vector<MambaBlockCache> s_mamba_caches; // indexed by block b
    std::vector<int16_t>         s_raw_pcm16;
    std::vector<float>           s_in16_f32;
    size_t                       s_resamp_done_16k = 0;
    std::vector<float>           s_wav48;
    std::vector<float>           s_padded48;
    bool                         s_left_padded     = false;
    int                          s_frames_done     = 0;
    std::vector<float>           s_spec_re;      // [T_done, n_bins]
    std::vector<float>           s_spec_im;      // [T_done, n_bins]
    std::vector<float>           s_dec1_bt;      // [T_done, B, W] (frame-major so appending T_new is O(1)!)
    // Incremental Stage-2 decoder + iSTFT overlap-add + 48k->16k downsample state (keeps EOS latency O(1)!)
    int                          s_dec2_frames_done = 0;
    std::vector<float>           s_ola_out;      // padded 48 kHz overlap-add numerator
    std::vector<float>           s_ola_wsum;     // padded 48 kHz overlap-add window^2 denominator
    size_t                       s_clean48_done  = 0;
    std::vector<float>           s_clean48;      // finalized 48 kHz clean samples
    size_t                       s_down3_done_16k = 0;
    std::vector<int16_t>         s_clean16_pcm;  // finalized 16 kHz clean PCM16 samples
    double                       s_accum_resamp_ms   = 0.0;
    double                       s_accum_stft_ms     = 0.0;
    double                       s_accum_backbone_ms = 0.0;
    double                       s_accum_mamba_ms    = 0.0;
    double                       s_accum_dec1_ms     = 0.0;
    double                       s_accum_dec2_ms     = 0.0;

    ~Impl() { reset(); }

    void init_up3_kernel() {
        constexpr int    orig      = 1;
        constexpr int    newf      = 3;
        constexpr int    lpf_width = 6;
        constexpr double rolloff   = 0.99;
        const double base_freq     = static_cast<double>(orig) * rolloff;
        up3_width                  = static_cast<int>(std::ceil(static_cast<double>(lpf_width) * orig / base_freq)); // 7
        const int    klen          = 2 * up3_width + orig; // 15
        const double scale         = base_freq / static_cast<double>(orig);
        up3_kernel.assign(static_cast<size_t>(newf) * klen, 0.0);
        for (int p = 0; p < newf; ++p) {
            double * kp = up3_kernel.data() + static_cast<size_t>(p) * klen;
            const double p_off = -static_cast<double>(p) / static_cast<double>(newf);
            for (int j = 0; j < klen; ++j) {
                const double idx = static_cast<double>(-up3_width + j) / static_cast<double>(orig);
                double t = (p_off + idx) * base_freq;
                if (t < -lpf_width) t = -lpf_width;
                if (t >  lpf_width) t =  lpf_width;
                const double c    = std::cos(t * kPi / (2.0 * static_cast<double>(lpf_width)));
                const double win  = c * c;
                const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
                kp[j] = sinc * win * scale;
            }
        }
        // Mirror 48k -> 16k decimation kernel (orig=3, newf=1 — bit-exact to HiggsCodecEncoder::resample_sinc!)
        {
            constexpr int    d_orig      = 3;
            constexpr int    d_newf      = 1;
            const double     d_base_freq = static_cast<double>(d_newf) * rolloff;
            down3_width                  = static_cast<int>(std::ceil(static_cast<double>(lpf_width) * d_orig / d_base_freq)); // 19
            const int        d_klen      = 2 * down3_width + d_orig; // 41
            const double     d_scale     = d_base_freq / static_cast<double>(d_orig);
            down3_kernel.assign(static_cast<size_t>(d_klen), 0.0);
            for (int j = 0; j < d_klen; ++j) {
                const double idx = static_cast<double>(-down3_width + j) / static_cast<double>(d_orig);
                double t = idx * d_base_freq;
                if (t < -lpf_width) t = -lpf_width;
                if (t >  lpf_width) t =  lpf_width;
                const double c    = std::cos(t * kPi / (2.0 * static_cast<double>(lpf_width)));
                const double win  = c * c;
                const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
                down3_kernel[static_cast<size_t>(j)] = sinc * win * d_scale;
            }
        }
    }

    void reset() {
        auto free_alloc = [](ggml_gallocr_t & a) {
            if (a) {
                ggml_gallocr_free(a);
                a = nullptr;
            }
        };
        free_alloc(allocr_attn);
        free_alloc(allocr_attn_stream_init);
        free_alloc(allocr_attn_stream_kv);
        free_alloc(allocr_mamba_pre);
        free_alloc(allocr_mamba_pre_stream);
        free_alloc(allocr_mamba_post);
        free_alloc(allocr_dec);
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
        encoders.clear();
        blocks.clear();
        dec_heads.clear();
        band_embedding.clear();
        lookahead_embedding.clear();
        s_attn_caches.clear();
        s_mamba_caches.clear();
    }

    // Run one DualPathAttention block on Vulkan0: x [512, T, 46] -> [512, T, 46]
    // When cache != nullptr, uses & updates causal KV cache at positions [t_offset .. t_offset + T - 1]!
    void run_attn_block(
        const BlockWeights & bw,
        std::vector<float> & feat,
        int                  T,
        int                  B,
        AttnBlockCache *     cache    = nullptr,
        int                  t_offset = 0) {
        const int W     = cfg.width;      // 512
        const int H     = cfg.num_heads;  // 8
        const int Dh    = W / H;          // 64
        const int win   = cfg.attention_window_frames > 0 ? cfg.attention_window_frames : (t_offset + T);
        const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        const int64_t T_pad = GGML_PAD(T, 64);

        const int keep = (cache && cache->t_hist > 0) ? std::min(cache->t_hist, std::max(0, win - T)) : 0;
        const int T_kv = keep + T;

        const size_t max_nodes = 512;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (ctx_buf.size() < ctx_size) ctx_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, T, B);
        ggml_tensor * t_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_tensor * t_mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T_kv, T_pad, 1, 1);
        ggml_tensor * t_k_hist = nullptr;
        ggml_tensor * t_v_hist = nullptr;
        ggml_set_input(t_x);
        ggml_set_input(t_pos);
        ggml_set_input(t_mask);
        if (keep > 0) {
            t_k_hist = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, keep, H, B);
            t_v_hist = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, keep, H, B);
            ggml_set_input(t_k_hist);
            ggml_set_input(t_v_hist);
        }

        // 1. TimeTransformer along T (batched over B=46 bands)
        const auto & ta = bw.time_attn;
        ggml_tensor * n1  = ln_3d(ctx, t_x, ta.norm1_w, ta.norm1_b);
        ggml_tensor * qkv = lin_3d(ctx, n1, ta.qkv_w, ta.qkv_b); // [1536, T, B]

        ggml_tensor * q = ggml_view_4d(ctx, qkv, Dh, H, T, B, Dh * sizeof(float), qkv->nb[1], qkv->nb[2], 0);
        ggml_tensor * k = ggml_view_4d(ctx, qkv, Dh, H, T, B, Dh * sizeof(float), qkv->nb[1], qkv->nb[2], W * sizeof(float));
        ggml_tensor * v = ggml_view_4d(ctx, qkv, Dh, H, T, B, Dh * sizeof(float), qkv->nb[1], qkv->nb[2], 2 * W * sizeof(float));

        q = ggml_rope_ext(ctx, ggml_cont(ctx, q), t_pos, nullptr, Dh, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, ggml_cont(ctx, k), t_pos, nullptr, Dh, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        v = ggml_cont(ctx, v);

        ggml_tensor * qp        = ggml_permute(ctx, q, 0, 2, 1, 3); // [Dh, T, H, B]
        ggml_tensor * k_new_f32 = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)); // [Dh, T, H, B] F32 (real node!)
        ggml_tensor * v_new_f32 = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)); // [Dh, T, H, B] F32 (real node!)
        ggml_tensor * k_new_p   = ggml_cpy(ctx, k_new_f32, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, T, H, B));
        ggml_tensor * v_new_p   = ggml_cpy(ctx, v_new_f32, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, T, H, B));
        ggml_tensor * kp        = (keep > 0) ? ggml_concat(ctx, t_k_hist, k_new_p, 1) : k_new_p;
        ggml_tensor * vp        = (keep > 0) ? ggml_concat(ctx, t_v_hist, v_new_p, 1) : v_new_p;
        if (cache) {
            ggml_set_output(k_new_f32);
            ggml_set_output(v_new_f32);
        }
        ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, t_mask, scale, 0.0f, 0.0f); // [Dh, H, T, B]

        if (cfg.exclusive_time) {
            ggml_tensor * ov = ggml_sum_rows(ctx, ggml_mul(ctx, ao, v));
            ggml_tensor * vv = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, v)), 1e-6f, 1e30f);
            ao = ggml_sub(ctx, ao, ggml_mul(ctx, v, ggml_div(ctx, ov, vv)));
        }

        ao = ggml_reshape_3d(ctx, ao, W, T, B);
        ggml_tensor * x  = ggml_add(ctx, t_x, lin_3d(ctx, ao, ta.proj_w, ta.proj_b));
        ggml_tensor * n2 = ln_3d(ctx, x, ta.norm2_w, ta.norm2_b);
        ggml_tensor * ff = ggml_gelu_erf(ctx, lin_3d(ctx, n2, ta.ffn0_w, ta.ffn0_b));
        x = ggml_add(ctx, x, lin_3d(ctx, ff, ta.ffn3_w, ta.ffn3_b));

        // 2. BandTransformer across B=46 bands (batched over T frames)
        const auto & ba = bw.band_attn;
        ggml_tensor * xb   = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)); // [W, B, T]
        ggml_tensor * bn1  = ln_3d(ctx, xb, ba.norm1_w, ba.norm1_b);
        ggml_tensor * bqkv = lin_3d(ctx, bn1, ba.qkv_w, ba.qkv_b); // [1536, B, T]

        ggml_tensor * bq = ggml_cont(ctx, ggml_view_4d(ctx, bqkv, Dh, H, B, T, Dh * sizeof(float), bqkv->nb[1], bqkv->nb[2], 0));
        ggml_tensor * bk = ggml_cont(ctx, ggml_view_4d(ctx, bqkv, Dh, H, B, T, Dh * sizeof(float), bqkv->nb[1], bqkv->nb[2], W * sizeof(float)));
        ggml_tensor * bv = ggml_cont(ctx, ggml_view_4d(ctx, bqkv, Dh, H, B, T, Dh * sizeof(float), bqkv->nb[1], bqkv->nb[2], 2 * W * sizeof(float)));

        ggml_tensor * bqp = ggml_permute(ctx, bq, 0, 2, 1, 3); // [Dh, B, H, T]
        ggml_tensor * bkp = ggml_cpy(ctx, ggml_permute(ctx, bk, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, B, H, T));
        ggml_tensor * bvp = ggml_cpy(ctx, ggml_permute(ctx, bv, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Dh, B, H, T));
        ggml_tensor * bao = ggml_flash_attn_ext(ctx, bqp, bkp, bvp, nullptr, scale, 0.0f, 0.0f); // [Dh, H, B, T]

        if (cfg.exclusive_band) {
            ggml_tensor * ov = ggml_sum_rows(ctx, ggml_mul(ctx, bao, bv));
            ggml_tensor * vv = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, bv)), 1e-6f, 1e30f);
            bao = ggml_sub(ctx, bao, ggml_mul(ctx, bv, ggml_div(ctx, ov, vv)));
        }

        bao = ggml_reshape_3d(ctx, bao, W, B, T);
        xb  = ggml_add(ctx, xb, lin_3d(ctx, bao, ba.proj_w, ba.proj_b));
        ggml_tensor * bn2 = ln_3d(ctx, xb, ba.norm2_w, ba.norm2_b);
        ggml_tensor * bff = ggml_gelu_erf(ctx, lin_3d(ctx, bn2, ba.ffn1_w, ba.ffn1_b));
        xb  = ggml_add(ctx, xb, lin_3d(ctx, bff, ba.ffn2_w, ba.ffn2_b));

        ggml_tensor * out = ggml_cont(ctx, ggml_permute(ctx, xb, 0, 2, 1, 3)); // [W, T, B]
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, out);
        if (cache) {
            ggml_build_forward_expand(gf, k_new_f32);
            ggml_build_forward_expand(gf, v_new_f32);
        }
        ggml_gallocr_t a_use = !cache ? allocr_attn : (keep > 0 ? allocr_attn_stream_kv : allocr_attn_stream_init);
        if (!ggml_gallocr_alloc_graph(a_use, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: attn gallocr_alloc_graph failed");
        }

        std::vector<int32_t> pos(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) pos[static_cast<size_t>(t)] = t_offset + t;

        // Causal + sliding window mask [T_kv, T_pad] F16
        const size_t mask_elems = static_cast<size_t>(T_kv) * T_pad;
        mask_f32_scratch.assign(mask_elems, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < T; ++i) {
            const int j0 = std::max(0, keep + i - win + 1);
            const int j1 = std::min(T_kv - 1, keep + i);
            float * row  = mask_f32_scratch.data() + static_cast<size_t>(i) * T_kv;
            for (int j = j0; j <= j1; ++j) row[j] = 0.0f;
        }
        mask_f16_scratch.resize(mask_elems);
        ggml_fp32_to_fp16_row(mask_f32_scratch.data(), mask_f16_scratch.data(), static_cast<int64_t>(mask_elems));

        ggml_backend_tensor_set(t_x, feat.data(), 0, feat.size() * sizeof(float));
        ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask, mask_f16_scratch.data(), 0, mask_elems * sizeof(ggml_fp16_t));

        if (keep > 0) {
            const int n_bh = B * H;
            const size_t slice_elems = static_cast<size_t>(keep) * Dh;
            const size_t total_elems = static_cast<size_t>(n_bh) * slice_elems;
            k_hist_flat.resize(total_elems);
            v_hist_flat.resize(total_elems);
            const size_t skip = static_cast<size_t>(cache->t_hist - keep) * Dh;
            for (int idx = 0; idx < n_bh; ++idx) {
                std::memcpy(k_hist_flat.data() + static_cast<size_t>(idx) * slice_elems,
                            cache->k_bh[static_cast<size_t>(idx)].data() + skip,
                            slice_elems * sizeof(ggml_fp16_t));
                std::memcpy(v_hist_flat.data() + static_cast<size_t>(idx) * slice_elems,
                            cache->v_bh[static_cast<size_t>(idx)].data() + skip,
                            slice_elems * sizeof(ggml_fp16_t));
            }
            ggml_backend_tensor_set(t_k_hist, k_hist_flat.data(), 0, total_elems * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(t_v_hist, v_hist_flat.data(), 0, total_elems * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: attn graph_compute failed");
        }
        ggml_backend_tensor_get(out, feat.data(), 0, feat.size() * sizeof(float));

        if (cache) {
            const int n_bh = B * H;
            const size_t new_slice = static_cast<size_t>(T) * Dh;
            const size_t new_total = static_cast<size_t>(n_bh) * new_slice;
            std::vector<float> k_tmp_f32(new_total);
            std::vector<float> v_tmp_f32(new_total);
            ggml_backend_tensor_get(k_new_f32, k_tmp_f32.data(), 0, new_total * sizeof(float));
            ggml_backend_tensor_get(v_new_f32, v_tmp_f32.data(), 0, new_total * sizeof(float));
            k_new_flat.resize(new_total);
            v_new_flat.resize(new_total);
            ggml_fp32_to_fp16_row(k_tmp_f32.data(), k_new_flat.data(), static_cast<int64_t>(new_total));
            ggml_fp32_to_fp16_row(v_tmp_f32.data(), v_new_flat.data(), static_cast<int64_t>(new_total));

            const int new_t_hist = cache->t_hist + T;
            const int trim_frames = std::max(0, new_t_hist - win);
            for (int idx = 0; idx < n_bh; ++idx) {
                auto & kv = cache->k_bh[static_cast<size_t>(idx)];
                auto & vv = cache->v_bh[static_cast<size_t>(idx)];
                const ggml_fp16_t * kn = k_new_flat.data() + static_cast<size_t>(idx) * new_slice;
                const ggml_fp16_t * vn = v_new_flat.data() + static_cast<size_t>(idx) * new_slice;
                kv.insert(kv.end(), kn, kn + new_slice);
                vv.insert(vv.end(), vn, vn + new_slice);
                if (trim_frames > 0) {
                    const size_t drop = static_cast<size_t>(trim_frames) * Dh;
                    kv.erase(kv.begin(), kv.begin() + static_cast<std::ptrdiff_t>(drop));
                    vv.erase(vv.begin(), vv.begin() + static_cast<std::ptrdiff_t>(drop));
                }
            }
            cache->t_hist = new_t_hist - trim_frames;
        }
        ggml_free(ctx);
    }

    // Pre-scan GPU graph + 8-thread AVX-512 Mamba-1 selective_scan -> writes y_out [1024, L, B]
    // Does NOT run out_proj (merged into run_bimamba's single post-scan GPU graph!).
    void run_mamba_pre_and_scan(
        const MambaDirWeights &    mw,
        const std::vector<float> & x_in,
        int                        L,
        int                        B,
        std::vector<float> &       y_out,
        double &                   mamba_scan_ms,
        MambaBlockCache *          mcache = nullptr) {
        const int W = cfg.width;            // 512
        const int C = W * cfg.mamba_expand; // 1024
        const int K = cfg.mamba_conv;       // 4
        const size_t max_nodes = 256;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (ctx_buf.size() < ctx_size) ctx_buf.resize(ctx_size);

        const size_t clb  = static_cast<size_t>(C) * L * B;
        const size_t xplb = static_cast<size_t>(64) * L * B;
        u_host.resize(clb);
        dt_host.resize(clb);
        xp_host.resize(xplb);
        z_host.resize(clb);

        {
            ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

            ggml_tensor * t_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, L, B);
            ggml_set_input(t_x);
            ggml_tensor * t_chist = nullptr;
            if (mcache) {
                t_chist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K - 1, C, B);
                ggml_set_input(t_chist);
            }

            ggml_tensor * xz = lin_3d(ctx, t_x, mw.in_proj_w, nullptr); // [2048, L, B]
            ggml_tensor * u  = ggml_cont(ctx, ggml_view_3d(ctx, xz, C, L, B, xz->nb[1], xz->nb[2], 0));
            ggml_tensor * z  = ggml_cont(ctx, ggml_view_3d(ctx, xz, C, L, B, xz->nb[1], xz->nb[2], C * sizeof(float)));

            // Causal depthwise conv1d via ggml_ssm_conv: [K-1 + L, C, B]
            ggml_tensor * u_lc = ggml_cont(ctx, ggml_permute(ctx, u, 1, 0, 2, 3)); // [L, C, B]
            ggml_tensor * u_pad = mcache
                ? ggml_concat(ctx, t_chist, u_lc, 0)
                : ggml_pad_ext(ctx, u_lc, K - 1, 0, 0, 0, 0, 0, 0, 0);
            ggml_tensor * u_next_chist = nullptr;
            if (mcache) {
                u_next_chist = ggml_cont(ctx, ggml_view_3d(ctx, u_pad, K - 1, C, B, u_pad->nb[1], u_pad->nb[2], static_cast<size_t>(L) * sizeof(float)));
                ggml_set_output(u_next_chist);
            }
            ggml_tensor * u_conv = ggml_ssm_conv(ctx, u_pad, mw.conv_w); // [C, L, B]
            u_conv = ggml_add(ctx, u_conv, ggml_reshape_3d(ctx, mw.conv_b, C, 1, 1));
            ggml_tensor * u_silu = ggml_silu(ctx, u_conv); // [C, L, B]

            ggml_tensor * xp   = lin_3d(ctx, u_silu, mw.x_proj_w, nullptr); // [64, L, B]
            ggml_tensor * dt_r = ggml_cont(ctx, ggml_view_3d(ctx, xp, 32, L, B, xp->nb[1], xp->nb[2], 0));
            ggml_tensor * dt   = ggml_softplus(ctx, lin_3d(ctx, dt_r, mw.dt_proj_w, mw.dt_proj_b)); // [C, L, B]

            ggml_set_output(u_silu);
            ggml_set_output(dt);
            ggml_set_output(xp);
            ggml_set_output(z);

            ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
            ggml_build_forward_expand(gf, u_silu);
            ggml_build_forward_expand(gf, dt);
            ggml_build_forward_expand(gf, xp);
            ggml_build_forward_expand(gf, z);
            if (u_next_chist) ggml_build_forward_expand(gf, u_next_chist);

            ggml_gallocr_t m_use = mcache ? allocr_mamba_pre_stream : allocr_mamba_pre;
            if (!ggml_gallocr_alloc_graph(m_use, gf)) {
                ggml_free(ctx);
                throw std::runtime_error("VoiceIsolator: mamba pre gallocr failed");
            }
            ggml_backend_tensor_set(t_x, x_in.data(), 0, x_in.size() * sizeof(float));
            if (mcache) {
                ggml_backend_tensor_set(t_chist, mcache->conv_hist.data(), 0, mcache->conv_hist.size() * sizeof(float));
            }
            const ggml_status st = ggml_backend_graph_compute(backend, gf);
            if (st != GGML_STATUS_SUCCESS) {
                ggml_free(ctx);
                throw std::runtime_error("VoiceIsolator: mamba pre graph_compute failed");
            }
            ggml_backend_tensor_get(u_silu, u_host.data(), 0, clb * sizeof(float));
            ggml_backend_tensor_get(dt, dt_host.data(), 0, clb * sizeof(float));
            ggml_backend_tensor_get(xp, xp_host.data(), 0, xplb * sizeof(float));
            ggml_backend_tensor_get(z, z_host.data(), 0, clb * sizeof(float));
            if (mcache) {
                ggml_backend_tensor_get(u_next_chist, mcache->conv_hist.data(), 0, mcache->conv_hist.size() * sizeof(float));
            }
            ggml_free(ctx);
        }

        // 16-state Mamba-1 selective_scan on CPU (8 threads + AVX-512/AVX2 fast exp)
        y_out.resize(clb);
        const auto ts0 = std::chrono::steady_clock::now();
        run_mamba_scan_cpu(u_host.data(), dt_host.data(), xp_host.data(), z_host.data(),
                           mw.neg_A.data(), mw.D.data(), B, L, cpu_threads, y_out.data(),
                           mcache ? mcache->ssm_state.data() : nullptr);
        mamba_scan_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }

    // Apply BidirectionalMamba (or causal forward-only) + residual with MERGED single post-scan GPU graph!
    void run_bimamba(
        const BiMambaWeights & bm,
        std::vector<float> &   x,
        int                    L,
        int                    B,
        double &               mamba_scan_ms,
        MambaBlockCache *      mcache = nullptr) {
        const int W = cfg.width;
        const int C = W * cfg.mamba_expand; // 1024
        run_mamba_pre_and_scan(bm.fwd, x, L, B, y_fwd_host, mamba_scan_ms, bm.causal ? mcache : nullptr);

        if (!bm.causal) {
            x_rev_host.resize(x.size());
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < L; ++t) {
                    std::memcpy(x_rev_host.data() + (static_cast<size_t>(b) * L + t) * W,
                                x.data() + (static_cast<size_t>(b) * L + (L - 1 - t)) * W,
                                static_cast<size_t>(W) * sizeof(float));
                }
            }
            run_mamba_pre_and_scan(bm.bwd, x_rev_host, L, B, y_bwd_rev_host, mamba_scan_ms, nullptr);
            // Flip y_bwd back along L so it aligns with x and y_fwd
            y_bwd_host.resize(y_bwd_rev_host.size());
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < L; ++t) {
                    std::memcpy(y_bwd_host.data() + (static_cast<size_t>(b) * L + t) * C,
                                y_bwd_rev_host.data() + (static_cast<size_t>(b) * L + (L - 1 - t)) * C,
                                static_cast<size_t>(C) * sizeof(float));
                }
            }
        }

        // Single merged post-scan GPU graph: out_proj(y_fwd)[+out_proj(y_bwd)] -> +x -> output_proj -> norm -> +x
        const size_t max_nodes = 128;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (ctx_buf.size() < ctx_size) ctx_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        ggml_tensor * t_yf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, L, B);
        ggml_tensor * t_x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, L, B);
        ggml_tensor * t_yb = nullptr;
        ggml_set_input(t_yf);
        ggml_set_input(t_x);

        ggml_tensor * fwd = ggml_add(ctx, lin_3d(ctx, t_yf, bm.fwd.out_proj_w, nullptr), t_x);
        ggml_tensor * comb = fwd;
        if (!bm.causal) {
            t_yb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, L, B);
            ggml_set_input(t_yb);
            ggml_tensor * bwd = ggml_add(ctx, lin_3d(ctx, t_yb, bm.bwd.out_proj_w, nullptr), t_x);
            comb = ggml_concat(ctx, fwd, bwd, 0); // [1024, L, B]
        }
        ggml_tensor * p   = lin_3d(ctx, comb, bm.out_proj_w, bm.out_proj_b);
        ggml_tensor * out = ggml_add(ctx, t_x, ln_3d(ctx, p, bm.norm_w, bm.norm_b));
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, out);
        if (!ggml_gallocr_alloc_graph(allocr_mamba_post, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: bimamba post gallocr failed");
        }
        ggml_backend_tensor_set(t_yf, y_fwd_host.data(), 0, y_fwd_host.size() * sizeof(float));
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
        if (t_yb) {
            ggml_backend_tensor_set(t_yb, y_bwd_host.data(), 0, y_bwd_host.size() * sizeof(float));
        }
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: bimamba post compute failed");
        }
        ggml_backend_tensor_get(out, x.data(), 0, x.size() * sizeof(float));
        ggml_free(ctx);
    }

    void run_mamba_block(
        const BlockWeights & bw,
        std::vector<float> & feat,
        int                  T,
        int                  B,
        double &             mamba_scan_ms,
        MambaBlockCache *    mcache = nullptr) {
        const int W = cfg.width;
        // 1. time_mamba on [W, T, B] (causal, stateful across streaming chunks!)
        run_bimamba(bw.time_mamba, feat, T, B, mamba_scan_ms, mcache);

        // 2. Transpose [W, T, B] -> [W, B, T] for freq_mamba (bidirectional across bands, stateless across time)
        fbuf_host.resize(feat.size());
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                std::memcpy(fbuf_host.data() + (static_cast<size_t>(t) * B + b) * W,
                            feat.data() + (static_cast<size_t>(b) * T + t) * W,
                            static_cast<size_t>(W) * sizeof(float));
            }
        }
        run_bimamba(bw.freq_mamba, fbuf_host, B, T, mamba_scan_ms, nullptr);

        // 3. Transpose back [W, B, T] -> [W, T, B]
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                std::memcpy(feat.data() + (static_cast<size_t>(b) * T + t) * W,
                            fbuf_host.data() + (static_cast<size_t>(t) * B + b) * W,
                            static_cast<size_t>(W) * sizeof(float));
            }
        }
    }

    // Batched denoise decoder stage 1 (LN -> Linear(512->512) -> GELU across all 46 bands in 1 GPU GEMM!)
    void run_decoder_stage1(std::vector<float> & feat, int T, int B) {
        const int W = cfg.width;
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                float * row = feat.data() + (static_cast<size_t>(b) * T + t) * W;
                for (int w = 0; w < W; ++w) {
                    row[w] = row[w] * dec_cond_scale[static_cast<size_t>(w)] + dec_cond_shift[static_cast<size_t>(w)];
                }
            }
        }

        // Pad T < 16 to 16 so Vulkan batched GEMM stays on the CoopMat1 16x16 fast path (~3 ms vs 177 ms!)
        const int T_gpu = std::max(T, 16);
        std::vector<float> padded_feat;
        const float * in_ptr = feat.data();
        if (T_gpu != T) {
            padded_feat.assign(static_cast<size_t>(B) * T_gpu * W, 0.0f);
            for (int b = 0; b < B; ++b) {
                std::memcpy(padded_feat.data() + static_cast<size_t>(b) * T_gpu * W,
                            feat.data() + static_cast<size_t>(b) * T * W,
                            static_cast<size_t>(T) * W * sizeof(float));
            }
            in_ptr = padded_feat.data();
        }

        const size_t max_nodes = 128;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (ctx_buf.size() < ctx_size) ctx_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});
        ggml_tensor * t_f = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, T_gpu, B);
        ggml_set_input(t_f);

        ggml_tensor * n = ggml_norm(ctx, t_f, 1e-5f);
        n = ggml_add(ctx, ggml_mul(ctx, n, dec_head_ln_w), dec_head_ln_b);
        ggml_tensor * h = ggml_add(ctx, ggml_mul_mat(ctx, dec_head_w1_all, n), dec_head_b1_all);
        ggml_tensor * o = ggml_gelu_erf(ctx, h);
        ggml_set_output(o);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, o);
        if (!ggml_gallocr_alloc_graph(allocr_dec, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: decoder gallocr failed");
        }
        ggml_backend_tensor_set(t_f, in_ptr, 0, static_cast<size_t>(B) * T_gpu * W * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("VoiceIsolator: decoder graph_compute failed");
        }
        if (T_gpu != T) {
            ggml_backend_tensor_get(o, padded_feat.data(), 0, padded_feat.size() * sizeof(float));
            for (int b = 0; b < B; ++b) {
                std::memcpy(feat.data() + static_cast<size_t>(b) * T * W,
                            padded_feat.data() + static_cast<size_t>(b) * T_gpu * W,
                            static_cast<size_t>(T) * W * sizeof(float));
            }
        } else {
            ggml_backend_tensor_get(o, feat.data(), 0, feat.size() * sizeof(float));
        }
        ggml_free(ctx);
    }

    // Encode T STFT frames [T, n_bins] -> feat [W, T, B]
    void encode_frames(
        const float *        spec_re_ptr,
        const float *        spec_im_ptr,
        int                  T,
        std::vector<float> & feat) {
        const auto & c = cfg;
        const int n_bins = c.n_fft / 2 + 1;
        const int B      = static_cast<int>(c.band_edges.size());
        const int W      = c.width;

        int la_idx = 0;
        for (size_t i = 0; i < c.lookahead_choices.size(); ++i) {
            if (c.lookahead_choices[i] == c.lookahead_frames) { la_idx = static_cast<int>(i); break; }
        }
        const float * la_emb = (lookahead_embedding.size() >= static_cast<size_t>(la_idx + 1) * W)
            ? (lookahead_embedding.data() + static_cast<size_t>(la_idx) * W)
            : nullptr;

        feat.resize(static_cast<size_t>(B) * T * W);
        const int nw = std::max(1, std::min(cpu_threads, B));
        auto enc_worker = [&](int tid) {
            std::vector<float> bin_in;
            for (int b = tid; b < B; b += nw) {
                const auto [s_bin, e_bin] = c.band_edges[static_cast<size_t>(b)];
                const int Wb = e_bin - s_bin;
                const int D  = 2 * Wb;
                const auto & enc = encoders[static_cast<size_t>(b)];
                const float * b_emb = band_embedding.data() + static_cast<size_t>(b) * W;
                bin_in.resize(static_cast<size_t>(D));

                for (int t = 0; t < T; ++t) {
                    const float * sre = spec_re_ptr + static_cast<size_t>(t) * n_bins + s_bin;
                    const float * sim = spec_im_ptr + static_cast<size_t>(t) * n_bins + s_bin;
                    double mean = 0.0;
                    for (int k = 0; k < Wb; ++k) {
                        bin_in[static_cast<size_t>(2 * k + 0)] = sre[k];
                        bin_in[static_cast<size_t>(2 * k + 1)] = sim[k];
                        mean += sre[k] + sim[k];
                    }
                    mean /= static_cast<double>(D);
                    double var = 0.0;
                    for (int k = 0; k < D; ++k) {
                        const double d = bin_in[static_cast<size_t>(k)] - mean;
                        var += d * d;
                    }
                    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(D)) + 1e-5f);
                    for (int k = 0; k < D; ++k) {
                        bin_in[static_cast<size_t>(k)] = (bin_in[static_cast<size_t>(k)] - static_cast<float>(mean)) * inv_std * enc.ln_w[static_cast<size_t>(k)] + enc.ln_b[static_cast<size_t>(k)];
                    }
                    float * dst = feat.data() + (static_cast<size_t>(b) * T + t) * W;
                    for (int w = 0; w < W; ++w) {
                        const float * wrow = enc.fc_w.data() + static_cast<size_t>(w) * D;
                        float acc = enc.fc_b[static_cast<size_t>(w)] + b_emb[w] + (la_emb ? la_emb[w] : 0.0f);
                        for (int k = 0; k < D; ++k) acc += wrow[k] * bin_in[static_cast<size_t>(k)];
                        dst[w] = acc;
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for (int th = 1; th < nw; ++th) pool.emplace_back(enc_worker, th);
        enc_worker(0);
        for (auto & th : pool) th.join();
    }

    // Process `T_new` causal streaming STFT frames starting at `s_frames_done`
    void process_stream_frames(int T_new) {
        if (T_new <= 0) return;
        const auto & c = cfg;
        const int n_fft  = c.n_fft;
        const int hop    = c.hop_length;
        const int n_bins = n_fft / 2 + 1;
        const int B      = static_cast<int>(c.band_edges.size());
        const int W      = c.width;
        const int t0_idx = s_frames_done;

        const auto ts0 = std::chrono::steady_clock::now();
        s_spec_re.resize(static_cast<size_t>(t0_idx + T_new) * n_bins);
        s_spec_im.resize(static_cast<size_t>(t0_idx + T_new) * n_bins);
        {
            std::vector<float> re(static_cast<size_t>(n_fft));
            std::vector<float> im(static_cast<size_t>(n_fft));
            for (int dt = 0; dt < T_new; ++dt) {
                const int t = t0_idx + dt;
                const float * src = s_padded48.data() + static_cast<size_t>(t) * hop;
                for (int n = 0; n < n_fft; ++n) {
                    re[static_cast<size_t>(n)] = src[n] * fft.hann[static_cast<size_t>(n)];
                    im[static_cast<size_t>(n)] = 0.0f;
                }
                fft.transform(re.data(), im.data(), false);
                std::memcpy(s_spec_re.data() + static_cast<size_t>(t) * n_bins, re.data(), static_cast<size_t>(n_bins) * sizeof(float));
                std::memcpy(s_spec_im.data() + static_cast<size_t>(t) * n_bins, im.data(), static_cast<size_t>(n_bins) * sizeof(float));
            }
        }
        std::vector<float> feat;
        encode_frames(
            s_spec_re.data() + static_cast<size_t>(t0_idx) * n_bins,
            s_spec_im.data() + static_cast<size_t>(t0_idx) * n_bins,
            T_new, feat);
        const auto ts1 = std::chrono::steady_clock::now();
        s_accum_stft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        double mamba_ms = 0.0;
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (blocks[b].is_mamba) {
                run_mamba_block(blocks[b], feat, T_new, B, mamba_ms, &s_mamba_caches[b]);
            } else {
                run_attn_block(blocks[b], feat, T_new, B, &s_attn_caches[b], t0_idx);
            }
        }
        const auto ts2 = std::chrono::steady_clock::now();
        s_accum_backbone_ms += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
        s_accum_mamba_ms    += mamba_ms;

        run_decoder_stage1(feat, T_new, B);
        // Append into frame-major s_dec1_bt [T_done, B, W]
        s_dec1_bt.resize(static_cast<size_t>(t0_idx + T_new) * B * W);
        for (int dt = 0; dt < T_new; ++dt) {
            for (int b = 0; b < B; ++b) {
                std::memcpy(s_dec1_bt.data() + (static_cast<size_t>(t0_idx + dt) * B + b) * W,
                            feat.data() + (static_cast<size_t>(b) * T_new + dt) * W,
                            static_cast<size_t>(W) * sizeof(float));
            }
        }
        const auto ts3 = std::chrono::steady_clock::now();
        s_accum_dec1_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
        s_frames_done = t0_idx + T_new;

        // Immediately run causal Stage-2 decoder + iSTFT + 48k->16k downsample for all frames whose lookahead is ready!
        const int la = c.causal ? c.lookahead_frames : 0;
        const int ready_dec2 = std::max(0, s_frames_done - la);
        if (ready_dec2 > s_dec2_frames_done) {
            decode_stream_frames_until(ready_dec2, s_frames_done, /*flush_tail=*/false);
        }
    }

    // Incrementally run Stage-2 band heads + 2048-pt iFFT overlap-add + 48k->16k polyphase downsample
    // for frames [s_dec2_frames_done .. target_t), keeping EOS CPU work strictly O(final_chunk)!
    void decode_stream_frames_until(int target_t, int T_clamp, bool flush_tail) {
        const auto td0 = std::chrono::steady_clock::now();
        const auto & c = cfg;
        const int n_fft  = c.n_fft;
        const int hop    = c.hop_length;
        const int pad    = n_fft / 2;
        const int n_bins = n_fft / 2 + 1;
        const int B      = static_cast<int>(c.band_edges.size());
        const int W      = c.width;
        const int la     = c.causal ? c.lookahead_frames : 0;
        const float bound = c.correction_bound;

        const int t_start = s_dec2_frames_done;
        const int n_new   = target_t - t_start;
        if (n_new > 0) {
            std::vector<float> delta_re(static_cast<size_t>(n_new) * n_bins, 0.0f);
            std::vector<float> delta_im(static_cast<size_t>(n_new) * n_bins, 0.0f);

            const int nw = std::max(1, std::min(cpu_threads, B));
            auto dec_worker = [&](int tid) {
                for (int b = tid; b < B; b += nw) {
                    const auto [s_bin, e_bin] = c.band_edges[static_cast<size_t>(b)];
                    const int Wb = e_bin - s_bin;
                    const auto & hd = dec_heads[static_cast<size_t>(b)];

                    for (int dt = 0; dt < n_new; ++dt) {
                        const int t     = t_start + dt;
                        const int t_src = std::min(t + la, T_clamp - 1);
                        const float * hrow = s_dec1_bt.data() + (static_cast<size_t>(t_src) * B + b) * W;
                        const float * sre  = s_spec_re.data() + static_cast<size_t>(t) * n_bins + s_bin;
                        const float * sim  = s_spec_im.data() + static_cast<size_t>(t) * n_bins + s_bin;
                        float *       dre  = delta_re.data() + static_cast<size_t>(dt) * n_bins + s_bin;
                        float *       dim  = delta_im.data() + static_cast<size_t>(dt) * n_bins + s_bin;

                        for (int k = 0; k < Wb; ++k) {
                            float raw4[4];
                            for (int j = 0; j < 4; ++j) {
                                const int row_i = k * 4 + j;
                                const float * wrow = hd.fc2_w.data() + static_cast<size_t>(row_i) * W;
                                float acc = hd.fc2_b[static_cast<size_t>(row_i)];
                                for (int w = 0; w < W; ++w) acc += wrow[w] * hrow[w];
                                raw4[j] = acc;
                            }
                            const float mr = 2.0f * std::tanh(raw4[0]);
                            const float mi = 2.0f * std::tanh(raw4[1]);
                            const float rr = std::tanh(raw4[2]);
                            const float ri = std::tanh(raw4[3]);
                            const float rn = std::max(1.0f, std::sqrt(rr * rr + ri * ri));
                            const float mag = std::sqrt(sre[k] * sre[k] + sim[k] * sim[k]);
                            const float res_r = (rr / rn) * (bound * mag);
                            const float res_i = (ri / rn) * (bound * mag);
                            dre[k] = (sre[k] * mr - sim[k] * mi) + res_r;
                            dim[k] = (sre[k] * mi + sim[k] * mr) + res_i;
                        }
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int th = 1; th < nw; ++th) pool.emplace_back(dec_worker, th);
            dec_worker(0);
            for (auto & th : pool) th.join();

            const size_t need_ola = static_cast<size_t>(target_t - 1) * hop + static_cast<size_t>(n_fft);
            if (s_ola_out.size() < need_ola) {
                s_ola_out.resize(need_ola, 0.0f);
                s_ola_wsum.resize(need_ola, 0.0f);
            }
            std::vector<float> re(static_cast<size_t>(n_fft));
            std::vector<float> im(static_cast<size_t>(n_fft));
            for (int dt = 0; dt < n_new; ++dt) {
                const int t = t_start + dt;
                const float * dre = delta_re.data() + static_cast<size_t>(dt) * n_bins;
                const float * dim = delta_im.data() + static_cast<size_t>(dt) * n_bins;
                re[0] = dre[0]; im[0] = 0.0f;
                re[n_fft / 2] = dre[n_fft / 2]; im[n_fft / 2] = 0.0f;
                for (int k = 1; k < n_fft / 2; ++k) {
                    re[static_cast<size_t>(k)]         = dre[k];
                    im[static_cast<size_t>(k)]         = dim[k];
                    re[static_cast<size_t>(n_fft - k)] = dre[k];
                    im[static_cast<size_t>(n_fft - k)] = -dim[k];
                }
                fft.transform(re.data(), im.data(), true);
                const size_t base = static_cast<size_t>(t) * hop;
                for (int n = 0; n < n_fft; ++n) {
                    const float wv = fft.hann[static_cast<size_t>(n)];
                    s_ola_out[base + n]  += re[static_cast<size_t>(n)] * wv;
                    s_ola_wsum[base + n] += wv * wv;
                }
            }
            s_dec2_frames_done = target_t;
        }

        // Finalize clean 48 kHz samples whose overlap-add windows are 100% complete
        const size_t N48 = s_wav48.size();
        const size_t ready_48 = flush_tail
            ? N48
            : std::min<size_t>(N48, static_cast<size_t>(std::max<int64_t>(0, static_cast<int64_t>(s_dec2_frames_done) * hop - pad)));
        if (ready_48 > s_clean48_done) {
            s_clean48.resize(ready_48);
            for (size_t i = s_clean48_done; i < ready_48; ++i) {
                const size_t pidx = static_cast<size_t>(pad) + i;
                const float ws = (pidx < s_ola_wsum.size()) ? s_ola_wsum[pidx] : 0.0f;
                const float d  = (ws > 1e-8f) ? (s_ola_out[pidx] / ws) : 0.0f;
                s_clean48[i] = s_wav48[i] + d;
            }
            s_clean48_done = ready_48;
        }

        // Incrementally downsample finalized clean48 -> 16 kHz PCM16 (bit-exact to resample_sinc 48k->16k!)
        const size_t total_16k = s_raw_pcm16.size();
        const int    d_klen    = 2 * down3_width + 3;
        size_t target_16k = 0;
        if (flush_tail) {
            target_16k = total_16k;
        } else if (s_clean48_done > static_cast<size_t>(down3_width + 3)) {
            target_16k = std::min(total_16k, (s_clean48_done - static_cast<size_t>(down3_width + 3)) / 3);
        }
        if (target_16k > s_down3_done_16k) {
            s_clean16_pcm.resize(target_16k);
            const int64_t in_len = static_cast<int64_t>(s_clean48_done);
            for (size_t i = s_down3_done_16k; i < target_16k; ++i) {
                const int64_t base_in = static_cast<int64_t>(i) * 3 - down3_width;
                const int j_lo = static_cast<int>(std::max<int64_t>(0, -base_in));
                const int j_hi = static_cast<int>(std::min<int64_t>(d_klen, in_len - base_in));
                double acc = 0.0;
                for (int j = j_lo; j < j_hi; ++j) {
                    acc += down3_kernel[static_cast<size_t>(j)] * static_cast<double>(s_clean48[static_cast<size_t>(base_in + j)]);
                }
                const float clamped = std::max(-1.0f, std::min(1.0f, static_cast<float>(acc)));
                s_clean16_pcm[i] = static_cast<int16_t>(std::lround(clamped * 32767.0f));
            }
            s_down3_done_16k = target_16k;
        }
        s_accum_dec2_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    // Incrementally upsample s_in16_f32[s_resamp_done_16k .. target_16k) -> s_wav48 (bit-exact to resample_sinc!)
    void upsample_16k_to_48k_until(size_t target_16k) {
        if (target_16k <= s_resamp_done_16k) return;
        const auto tr0 = std::chrono::steady_clock::now();
        const int64_t in_len = static_cast<int64_t>(s_in16_f32.size());
        const int     klen   = 2 * up3_width + 1;
        const size_t  old_48 = s_wav48.size();
        s_wav48.resize(target_16k * 3);
        for (size_t b = s_resamp_done_16k; b < target_16k; ++b) {
            const int64_t base_in = static_cast<int64_t>(b) - up3_width;
            const int j_lo = static_cast<int>(std::max<int64_t>(0, -base_in));
            const int j_hi = static_cast<int>(std::min<int64_t>(klen, in_len - base_in));
            for (int p = 0; p < 3; ++p) {
                const double * kp = up3_kernel.data() + static_cast<size_t>(p) * klen;
                double acc = 0.0;
                for (int j = j_lo; j < j_hi; ++j) {
                    acc += kp[j] * static_cast<double>(s_in16_f32[static_cast<size_t>(base_in + j)]);
                }
                s_wav48[b * 3 + static_cast<size_t>(p)] = static_cast<float>(acc);
            }
        }
        // Mirror into s_padded48 (offset by pad = 1024 once left-reflect pad is ready)
        const int pad = cfg.n_fft / 2;
        if (!s_left_padded && s_wav48.size() > static_cast<size_t>(pad)) {
            s_padded48.resize(static_cast<size_t>(pad) + s_wav48.size());
            for (int i = 0; i < pad; ++i) {
                s_padded48[static_cast<size_t>(pad - 1 - i)] = s_wav48[static_cast<size_t>(i + 1)];
            }
            std::memcpy(s_padded48.data() + pad, s_wav48.data(), s_wav48.size() * sizeof(float));
            s_left_padded = true;
        } else if (s_left_padded) {
            s_padded48.resize(static_cast<size_t>(pad) + s_wav48.size());
            std::memcpy(s_padded48.data() + pad + old_48,
                        s_wav48.data() + old_48,
                        (s_wav48.size() - old_48) * sizeof(float));
        }
        s_resamp_done_16k = target_16k;
        s_accum_resamp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
    }

    // Shared Decoder Stage 2 + iSTFT + residual add -> clean48
    std::vector<float> decode_stage2_and_istft(
        const float *        dec1_ptr,
        bool                 frame_major, // true: [T, B, W], false: [B, T, W]
        const float *        spec_re_ptr,
        const float *        spec_im_ptr,
        const float *        wav48_ptr,
        int                  N,
        int                  T) {
        const auto & c = cfg;
        const int n_fft  = c.n_fft;
        const int hop    = c.hop_length;
        const int pad    = n_fft / 2;
        const int N_pad  = N + 2 * pad;
        const int n_bins = n_fft / 2 + 1;
        const int B      = static_cast<int>(c.band_edges.size());
        const int W      = c.width;
        const int la     = c.causal ? c.lookahead_frames : 0;
        const float bound = c.correction_bound;

        std::vector<float> delta_re(static_cast<size_t>(T) * n_bins, 0.0f);
        std::vector<float> delta_im(static_cast<size_t>(T) * n_bins, 0.0f);

        const int nw = std::max(1, std::min(cpu_threads, B));
        auto dec_worker = [&](int tid) {
            for (int b = tid; b < B; b += nw) {
                const auto [s_bin, e_bin] = c.band_edges[static_cast<size_t>(b)];
                const int Wb = e_bin - s_bin;
                const auto & hd = dec_heads[static_cast<size_t>(b)];

                for (int t = 0; t < T; ++t) {
                    const int t_src = std::min(t + la, T - 1);
                    const float * hrow = frame_major
                        ? (dec1_ptr + (static_cast<size_t>(t_src) * B + b) * W)
                        : (dec1_ptr + (static_cast<size_t>(b) * T + t_src) * W);
                    const float * sre  = spec_re_ptr + static_cast<size_t>(t) * n_bins + s_bin;
                    const float * sim  = spec_im_ptr + static_cast<size_t>(t) * n_bins + s_bin;
                    float *       dre  = delta_re.data() + static_cast<size_t>(t) * n_bins + s_bin;
                    float *       dim  = delta_im.data() + static_cast<size_t>(t) * n_bins + s_bin;

                    for (int k = 0; k < Wb; ++k) {
                        float raw4[4];
                        for (int j = 0; j < 4; ++j) {
                            const int row_i = k * 4 + j;
                            const float * wrow = hd.fc2_w.data() + static_cast<size_t>(row_i) * W;
                            float acc = hd.fc2_b[static_cast<size_t>(row_i)];
                            for (int w = 0; w < W; ++w) acc += wrow[w] * hrow[w];
                            raw4[j] = acc;
                        }
                        const float mr = 2.0f * std::tanh(raw4[0]);
                        const float mi = 2.0f * std::tanh(raw4[1]);
                        const float rr = std::tanh(raw4[2]);
                        const float ri = std::tanh(raw4[3]);
                        const float rn = std::max(1.0f, std::sqrt(rr * rr + ri * ri));
                        const float mag = std::sqrt(sre[k] * sre[k] + sim[k] * sim[k]);
                        const float res_r = (rr / rn) * (bound * mag);
                        const float res_i = (ri / rn) * (bound * mag);
                        dre[k] = (sre[k] * mr - sim[k] * mi) + res_r;
                        dim[k] = (sre[k] * mi + sim[k] * mr) + res_i;
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for (int th = 1; th < nw; ++th) pool.emplace_back(dec_worker, th);
        dec_worker(0);
        for (auto & th : pool) th.join();

        std::vector<float> out_pad(static_cast<size_t>(N_pad), 0.0f);
        std::vector<float> win_sum(static_cast<size_t>(N_pad), 0.0f);
        std::vector<float> re(static_cast<size_t>(n_fft));
        std::vector<float> im(static_cast<size_t>(n_fft));
        for (int t = 0; t < T; ++t) {
            const float * dre = delta_re.data() + static_cast<size_t>(t) * n_bins;
            const float * dim = delta_im.data() + static_cast<size_t>(t) * n_bins;
            re[0] = dre[0]; im[0] = 0.0f;
            re[n_fft / 2] = dre[n_fft / 2]; im[n_fft / 2] = 0.0f;
            for (int k = 1; k < n_fft / 2; ++k) {
                re[static_cast<size_t>(k)]         = dre[k];
                im[static_cast<size_t>(k)]         = dim[k];
                re[static_cast<size_t>(n_fft - k)] = dre[k];
                im[static_cast<size_t>(n_fft - k)] = -dim[k];
            }
            fft.transform(re.data(), im.data(), true);
            const size_t base = static_cast<size_t>(t) * hop;
            for (int n = 0; n < n_fft; ++n) {
                const float wv = fft.hann[static_cast<size_t>(n)];
                out_pad[base + n] += re[static_cast<size_t>(n)] * wv;
                win_sum[base + n] += wv * wv;
            }
        }

        std::vector<float> clean48(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            const float ws = win_sum[static_cast<size_t>(pad + i)];
            const float d  = (ws > 1e-8f) ? (out_pad[static_cast<size_t>(pad + i)] / ws) : 0.0f;
            clean48[static_cast<size_t>(i)] = wav48_ptr[i] + d;
        }
        return clean48;
    }
};

VoiceIsolatorModel::VoiceIsolatorModel() : impl_(std::make_unique<Impl>()) {}
VoiceIsolatorModel::~VoiceIsolatorModel() = default;
VoiceIsolatorModel::VoiceIsolatorModel(VoiceIsolatorModel &&) noexcept = default;
VoiceIsolatorModel & VoiceIsolatorModel::operator=(VoiceIsolatorModel &&) noexcept = default;

bool VoiceIsolatorModel::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void VoiceIsolatorModel::unload() {
    if (impl_) impl_->reset();
}

const VoiceIsolatorConfig & VoiceIsolatorModel::config() const noexcept {
    return impl_->cfg;
}

const std::string & VoiceIsolatorModel::backend_name() const noexcept {
    return impl_->backend_name_str;
}

bool VoiceIsolatorModel::load(const std::string & gguf_path, VoiceIsolatorLoadOptions opts, std::string * err) {
    impl_->reset();
    impl_->cpu_threads = std::max(1, opts.cpu_threads);

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->owns_backend = true;
#ifdef LLAMA_VOICE_USE_VULKAN
        if (opts.use_vulkan) {
            try {
                if (ggml_backend_vk_reg() && ggml_backend_vk_get_device_count() > opts.gpu_device) {
                    impl_->backend = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
                }
            } catch (...) {
                impl_->backend = nullptr;
            }
        }
#endif
#ifdef LLAMA_VOICE_USE_METAL
        if (!impl_->backend && opts.use_vulkan) {
            ggml_backend_t mtl = ggml_backend_metal_init();
            if (mtl && ggml_backend_metal_supports_family(mtl, 7)) impl_->backend = mtl;
            else if (mtl) ggml_backend_free(mtl);
        }
#endif
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, impl_->cpu_threads);
        }
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize ggml backend for VoiceIsolatorModel";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);

    // Open stock Inworld realtime.gguf (audiocpp GGUF)
    ggml_context * ctx_gguf = nullptr;
    gguf_init_params gparams{true, &ctx_gguf};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !ctx_gguf) {
        if (err) *err = "Failed to open VoiceIsolator GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }

    auto & c = impl_->cfg;
    c.band_edges = compute_band_edges(c.sample_rate, c.n_fft);
    const int n_bands = static_cast<int>(c.band_edges.size()); // 46
    impl_->fft.init(c.n_fft);

    // Build compact GPU weight context (only backbone + batched decoder stage1 on GPU;
    // small encoders, Mamba A_log/D, and decoder stage2 kept on host FP32)
    const size_t n_gpu_tensors = 256;
    impl_->ctx_weights = ggml_init({ggml_tensor_overhead() * n_gpu_tensors, nullptr, true});

    const bool use_f16_dec = !(std::getenv("GGML_ARIFI_ISOLATOR_F16") && std::strcmp(std::getenv("GGML_ARIFI_ISOLATOR_F16"), "0") == 0);
    impl_->dec_head_w1_all = ggml_new_tensor_3d(impl_->ctx_weights, use_f16_dec ? GGML_TYPE_F16 : GGML_TYPE_F32, c.width, c.width, n_bands);
    impl_->dec_head_ln_w   = ggml_new_tensor_3d(impl_->ctx_weights, GGML_TYPE_F32, c.width, 1, n_bands);
    impl_->dec_head_ln_b   = ggml_new_tensor_3d(impl_->ctx_weights, GGML_TYPE_F32, c.width, 1, n_bands);
    impl_->dec_head_b1_all = ggml_new_tensor_3d(impl_->ctx_weights, GGML_TYPE_F32, c.width, 1, n_bands);

    // Map GGUF backbone tensors into GPU context (converting large projections F32->F16 on the fly!)
    std::vector<std::pair<int64_t, ggml_tensor *>> gpu_map;
    std::vector<std::pair<std::string, ggml_tensor *>> named_gpu;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * src = ggml_get_tensor(ctx_gguf, name.c_str());
        if (!src) continue;
        if (name.rfind("weights/blocks.", 0) == 0 &&
            name.find("A_log") == std::string::npos &&
            name.find(".D") != name.size() - 2) {
            const ggml_type dst_t = should_convert_f16(name, src) ? GGML_TYPE_F16 : src->type;
            ggml_tensor * dst = nullptr;
            if (name.find("conv1d.weight") != std::string::npos) {
                // Squeeze [4, 1, 1024] -> [4, 1024] for ggml_ssm_conv
                dst = ggml_new_tensor_2d(impl_->ctx_weights, GGML_TYPE_F32, src->ne[0], src->ne[2]);
            } else if (src->ne[2] > 1) {
                dst = ggml_new_tensor_3d(impl_->ctx_weights, dst_t, src->ne[0], src->ne[1], src->ne[2]);
            } else if (src->ne[1] > 1) {
                dst = ggml_new_tensor_2d(impl_->ctx_weights, dst_t, src->ne[0], src->ne[1]);
            } else {
                dst = ggml_new_tensor_1d(impl_->ctx_weights, dst_t, src->ne[0]);
            }
            ggml_set_name(dst, name.c_str());
            gpu_map.push_back({i, dst});
        }
    }

    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(impl_->ctx_weights, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate VoiceIsolator weight buffer on " + impl_->backend_name_str;
        ggml_free(ctx_gguf);
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open VoiceIsolator GGUF for streaming: " + gguf_path;
        ggml_free(ctx_gguf);
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    impl_->encoders.resize(static_cast<size_t>(n_bands));
    impl_->dec_heads.resize(static_cast<size_t>(n_bands));
    impl_->blocks.resize(c.block_types.size());
    for (size_t b = 0; b < c.block_types.size(); ++b) {
        impl_->blocks[b].is_mamba = (c.block_types[b] == "mamba");
    }

    std::vector<float> dec_w1_f32(static_cast<size_t>(c.width) * c.width * n_bands, 0.0f);
    std::vector<float> dec_ln_w_all(static_cast<size_t>(c.width) * n_bands, 0.0f);
    std::vector<float> dec_ln_b_all(static_cast<size_t>(c.width) * n_bands, 0.0f);
    std::vector<float> dec_b1_all(static_cast<size_t>(c.width) * n_bands, 0.0f);
    std::vector<float> cond_w, cond_b;

    const size_t data_offset = gguf_get_data_offset(gctx);
    std::vector<float> f32_buf;
    std::vector<ggml_fp16_t> f16_buf;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * src = ggml_get_tensor(ctx_gguf, name.c_str());
        if (!src) continue;
        const size_t n_elem = static_cast<size_t>(ggml_nelements(src));
        const size_t nbytes = ggml_nbytes(src);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);

        f32_buf.resize(n_elem);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(f32_buf.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = "Short read on VoiceIsolator tensor: " + name;
            ggml_free(ctx_gguf);
            gguf_free(gctx);
            impl_->reset();
            return false;
        }

        // Upload if mapped to GPU
        ggml_tensor * gpu_t = ggml_get_tensor(impl_->ctx_weights, name.c_str());
        if (gpu_t) {
            if (gpu_t->type == GGML_TYPE_F16) {
                f16_buf.resize(n_elem);
                ggml_fp32_to_fp16_row(f32_buf.data(), f16_buf.data(), static_cast<int64_t>(n_elem));
                ggml_backend_tensor_set(gpu_t, f16_buf.data(), 0, f16_buf.size() * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(gpu_t, f32_buf.data(), 0, nbytes);
            }
            continue;
        }

        // Host-resident tensors: embeddings, encoders, Mamba A_log/D, decoder condition & heads
        if (name == "weights/band_embedding") {
            impl_->band_embedding = f32_buf;
        } else if (name == "weights/lookahead_embedding.weight") {
            impl_->lookahead_embedding = f32_buf;
        } else if (name == "weights/denoise_decoder.condition.weight") {
            cond_w = f32_buf;
        } else if (name == "weights/denoise_decoder.condition.bias") {
            cond_b = f32_buf;
        } else if (name.rfind("weights/encoders.", 0) == 0) {
            const size_t d1 = name.find('.', 17);
            const int b = std::stoi(name.substr(17, d1 - 17));
            const std::string sub = name.substr(d1 + 1);
            if (b >= 0 && b < n_bands) {
                auto & e = impl_->encoders[static_cast<size_t>(b)];
                if      (sub == "0.weight") e.ln_w = f32_buf;
                else if (sub == "0.bias")   e.ln_b = f32_buf;
                else if (sub == "1.weight") e.fc_w = f32_buf;
                else if (sub == "1.bias")   e.fc_b = f32_buf;
            }
        } else if (name.rfind("weights/denoise_decoder.heads.", 0) == 0) {
            const size_t d1 = name.find('.', 30);
            const int b = std::stoi(name.substr(30, d1 - 30));
            const std::string sub = name.substr(d1 + 1);
            if (b >= 0 && b < n_bands) {
                auto & h = impl_->dec_heads[static_cast<size_t>(b)];
                if (sub == "0.weight") {
                    h.ln_w = f32_buf;
                    std::memcpy(dec_ln_w_all.data() + static_cast<size_t>(b) * c.width, f32_buf.data(), static_cast<size_t>(c.width) * sizeof(float));
                } else if (sub == "0.bias") {
                    h.ln_b = f32_buf;
                    std::memcpy(dec_ln_b_all.data() + static_cast<size_t>(b) * c.width, f32_buf.data(), static_cast<size_t>(c.width) * sizeof(float));
                } else if (sub == "1.weight") {
                    std::memcpy(dec_w1_f32.data() + static_cast<size_t>(b) * c.width * c.width, f32_buf.data(), static_cast<size_t>(c.width) * c.width * sizeof(float));
                } else if (sub == "1.bias") {
                    h.fc1_b = f32_buf;
                    std::memcpy(dec_b1_all.data() + static_cast<size_t>(b) * c.width, f32_buf.data(), static_cast<size_t>(c.width) * sizeof(float));
                } else if (sub == "3.weight") {
                    h.fc2_w = f32_buf;
                } else if (sub == "3.bias") {
                    h.fc2_b = f32_buf;
                }
            }
        } else if (name.rfind("weights/blocks.", 0) == 0) {
            const size_t d1 = name.find('.', 15);
            const int b = std::stoi(name.substr(15, d1 - 15));
            const std::string sub = name.substr(d1 + 1);
            if (b >= 0 && b < static_cast<int>(impl_->blocks.size())) {
                auto & blk = impl_->blocks[static_cast<size_t>(b)];
                auto store_ad = [&](MambaDirWeights & mw, bool is_a) {
                    if (is_a) {
                        mw.neg_A.resize(f32_buf.size());
                        for (size_t k = 0; k < f32_buf.size(); ++k) mw.neg_A[k] = -std::exp(f32_buf[k]);
                    } else {
                        mw.D = f32_buf;
                    }
                };
                if      (sub == "time_mamba.forward_blocks.A_log")  store_ad(blk.time_mamba.fwd, true);
                else if (sub == "time_mamba.forward_blocks.D")      store_ad(blk.time_mamba.fwd, false);
                else if (sub == "freq_mamba.forward_blocks.A_log")  store_ad(blk.freq_mamba.fwd, true);
                else if (sub == "freq_mamba.forward_blocks.D")      store_ad(blk.freq_mamba.fwd, false);
                else if (sub == "freq_mamba.backward_blocks.A_log") store_ad(blk.freq_mamba.bwd, true);
                else if (sub == "freq_mamba.backward_blocks.D")     store_ad(blk.freq_mamba.bwd, false);
            }
        }
    }
    ggml_free(ctx_gguf);
    gguf_free(gctx);

    // Upload batched decoder stage 1 weights to GPU
    if (impl_->dec_head_w1_all->type == GGML_TYPE_F16) {
        f16_buf.resize(dec_w1_f32.size());
        ggml_fp32_to_fp16_row(dec_w1_f32.data(), f16_buf.data(), static_cast<int64_t>(dec_w1_f32.size()));
        ggml_backend_tensor_set(impl_->dec_head_w1_all, f16_buf.data(), 0, f16_buf.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(impl_->dec_head_w1_all, dec_w1_f32.data(), 0, dec_w1_f32.size() * sizeof(float));
    }
    ggml_backend_tensor_set(impl_->dec_head_ln_w,   dec_ln_w_all.data(), 0, dec_ln_w_all.size() * sizeof(float));
    ggml_backend_tensor_set(impl_->dec_head_ln_b,   dec_ln_b_all.data(), 0, dec_ln_b_all.size() * sizeof(float));
    ggml_backend_tensor_set(impl_->dec_head_b1_all, dec_b1_all.data(),   0, dec_b1_all.size()   * sizeof(float));

    // Precompute decoder condition([1.0, 0.0]) -> scale = 1 + out[0..511], shift = out[512..1023]
    impl_->dec_cond_scale.assign(static_cast<size_t>(c.width), 1.0f);
    impl_->dec_cond_shift.assign(static_cast<size_t>(c.width), 0.0f);
    if (cond_w.size() == static_cast<size_t>(2 * 2 * c.width) && cond_b.size() == static_cast<size_t>(2 * c.width)) {
        for (int w = 0; w < c.width; ++w) {
            // controls = [1.0, 0.0] -> picks column 0 of weight [2, 1024] (row w, col 0 -> w*2 + 0)
            impl_->dec_cond_scale[static_cast<size_t>(w)] = 1.0f + cond_w[static_cast<size_t>(w) * 2 + 0] + cond_b[static_cast<size_t>(w)];
            impl_->dec_cond_shift[static_cast<size_t>(w)] = cond_w[static_cast<size_t>(c.width + w) * 2 + 0] + cond_b[static_cast<size_t>(c.width + w)];
        }
    }

    // Bind GPU block pointers
    auto req = [&](const std::string & nm) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(impl_->ctx_weights, nm.c_str());
        if (!t && err) *err = "Missing VoiceIsolator tensor: " + nm;
        return t;
    };
    auto bind_mamba_dir = [&](MambaDirWeights & mw, const std::string & p) -> bool {
        mw.in_proj_w  = req(p + ".in_proj.weight");
        mw.conv_w     = req(p + ".conv1d.weight");
        mw.conv_b     = req(p + ".conv1d.bias");
        mw.x_proj_w   = req(p + ".x_proj.weight");
        mw.dt_proj_w  = req(p + ".dt_proj.weight");
        mw.dt_proj_b  = req(p + ".dt_proj.bias");
        mw.out_proj_w = req(p + ".out_proj.weight");
        return mw.in_proj_w && mw.conv_w && mw.conv_b && mw.x_proj_w &&
               mw.dt_proj_w && mw.dt_proj_b && mw.out_proj_w && !mw.neg_A.empty() && !mw.D.empty();
    };

    for (size_t b = 0; b < impl_->blocks.size(); ++b) {
        const std::string bp = "weights/blocks." + std::to_string(b);
        auto & blk = impl_->blocks[b];
        if (!blk.is_mamba) {
            auto & ta = blk.time_attn;
            ta.norm1_w = req(bp + ".time_transformer.norm1.weight");
            ta.norm1_b = req(bp + ".time_transformer.norm1.bias");
            ta.qkv_w   = req(bp + ".time_transformer.attn.qkv.weight");
            ta.qkv_b   = req(bp + ".time_transformer.attn.qkv.bias");
            ta.proj_w  = req(bp + ".time_transformer.attn.proj.weight");
            ta.proj_b  = req(bp + ".time_transformer.attn.proj.bias");
            ta.norm2_w = req(bp + ".time_transformer.norm2.weight");
            ta.norm2_b = req(bp + ".time_transformer.norm2.bias");
            ta.ffn0_w  = req(bp + ".time_transformer.ffn.0.weight");
            ta.ffn0_b  = req(bp + ".time_transformer.ffn.0.bias");
            ta.ffn3_w  = req(bp + ".time_transformer.ffn.3.weight");
            ta.ffn3_b  = req(bp + ".time_transformer.ffn.3.bias");

            auto & ba = blk.band_attn;
            ba.norm1_w = req(bp + ".band_transformer.norm1.weight");
            ba.norm1_b = req(bp + ".band_transformer.norm1.bias");
            ba.qkv_w   = req(bp + ".band_transformer.self_attn.in_proj_weight");
            ba.qkv_b   = req(bp + ".band_transformer.self_attn.in_proj_bias");
            ba.proj_w  = req(bp + ".band_transformer.self_attn.out_proj.weight");
            ba.proj_b  = req(bp + ".band_transformer.self_attn.out_proj.bias");
            ba.norm2_w = req(bp + ".band_transformer.norm2.weight");
            ba.norm2_b = req(bp + ".band_transformer.norm2.bias");
            ba.ffn1_w  = req(bp + ".band_transformer.linear1.weight");
            ba.ffn1_b  = req(bp + ".band_transformer.linear1.bias");
            ba.ffn2_w  = req(bp + ".band_transformer.linear2.weight");
            ba.ffn2_b  = req(bp + ".band_transformer.linear2.bias");

            if (!ta.norm1_w || !ta.qkv_w || !ta.proj_w || !ta.ffn0_w || !ta.ffn3_w ||
                !ba.norm1_w || !ba.qkv_w || !ba.proj_w || !ba.ffn1_w || !ba.ffn2_w) {
                impl_->reset();
                return false;
            }
        } else {
            blk.time_mamba.causal = true;
            blk.time_mamba.out_proj_w = req(bp + ".time_mamba.output_proj.weight");
            blk.time_mamba.out_proj_b = req(bp + ".time_mamba.output_proj.bias");
            blk.time_mamba.norm_w     = req(bp + ".time_mamba.norm.weight");
            blk.time_mamba.norm_b     = req(bp + ".time_mamba.norm.bias");
            if (!bind_mamba_dir(blk.time_mamba.fwd, bp + ".time_mamba.forward_blocks") ||
                !blk.time_mamba.out_proj_w || !blk.time_mamba.norm_w) {
                impl_->reset();
                return false;
            }

            blk.freq_mamba.causal = false;
            blk.freq_mamba.out_proj_w = req(bp + ".freq_mamba.output_proj.weight");
            blk.freq_mamba.out_proj_b = req(bp + ".freq_mamba.output_proj.bias");
            blk.freq_mamba.norm_w     = req(bp + ".freq_mamba.norm.weight");
            blk.freq_mamba.norm_b     = req(bp + ".freq_mamba.norm.bias");
            if (!bind_mamba_dir(blk.freq_mamba.fwd, bp + ".freq_mamba.forward_blocks") ||
                !bind_mamba_dir(blk.freq_mamba.bwd, bp + ".freq_mamba.backward_blocks") ||
                !blk.freq_mamba.out_proj_w || !blk.freq_mamba.norm_w) {
                impl_->reset();
                return false;
            }
        }
    }

    impl_->init_up3_kernel();
    const auto buft = ggml_backend_get_default_buffer_type(impl_->backend);
    impl_->allocr_attn             = ggml_gallocr_new(buft);
    impl_->allocr_attn_stream_init = ggml_gallocr_new(buft);
    impl_->allocr_attn_stream_kv   = ggml_gallocr_new(buft);
    impl_->allocr_mamba_pre        = ggml_gallocr_new(buft);
    impl_->allocr_mamba_pre_stream = ggml_gallocr_new(buft);
    impl_->allocr_mamba_post       = ggml_gallocr_new(buft);
    impl_->allocr_dec              = ggml_gallocr_new(buft);
    if (!impl_->allocr_attn || !impl_->allocr_attn_stream_init || !impl_->allocr_attn_stream_kv ||
        !impl_->allocr_mamba_pre || !impl_->allocr_mamba_pre_stream || !impl_->allocr_mamba_post || !impl_->allocr_dec) {
        impl_->reset();
        return false;
    }
    stream_reset();
    return true;
}

std::vector<float> VoiceIsolatorModel::isolate(
    std::span<const float> audio_mono,
    int                    sample_rate,
    VoiceIsolatorStats *   stats) {
    if (!is_loaded()) throw std::runtime_error("VoiceIsolatorModel::isolate called before load()");
    if (audio_mono.empty()) return {};

    const auto t0 = std::chrono::steady_clock::now();
    const auto & c = impl_->cfg;

    // 1. Resample input to 48 kHz (Hann sinc matches fast high-quality 3x integer upsampling)
    std::vector<float> wav48 = (sample_rate == c.sample_rate)
        ? std::vector<float>(audio_mono.begin(), audio_mono.end())
        : HiggsCodecEncoder::resample_sinc(audio_mono, sample_rate, c.sample_rate, false);
    const auto t1 = std::chrono::steady_clock::now();

    const int N      = static_cast<int>(wav48.size());
    const int n_fft  = c.n_fft;       // 2048
    const int hop    = c.hop_length;  // 480
    const int pad    = n_fft / 2;     // 1024
    const int n_bins = n_fft / 2 + 1; // 1025
    const int B      = static_cast<int>(c.band_edges.size()); // 46

    // 2. Center-padded STFT (reflect pad if N > pad, else zero pad)
    const int N_pad = N + 2 * pad;
    std::vector<float> padded(static_cast<size_t>(N_pad), 0.0f);
    std::memcpy(padded.data() + pad, wav48.data(), static_cast<size_t>(N) * sizeof(float));
    if (N > pad) {
        for (int i = 0; i < pad; ++i) {
            padded[static_cast<size_t>(pad - 1 - i)] = wav48[static_cast<size_t>(i + 1)];
            padded[static_cast<size_t>(pad + N + i)] = wav48[static_cast<size_t>(N - 2 - i)];
        }
    }
    const int T = (N_pad - n_fft) / hop + 1;

    // spec_re/im [T, n_bins]
    std::vector<float> spec_re(static_cast<size_t>(T) * n_bins);
    std::vector<float> spec_im(static_cast<size_t>(T) * n_bins);
    {
        std::vector<float> re(static_cast<size_t>(n_fft));
        std::vector<float> im(static_cast<size_t>(n_fft));
        for (int t = 0; t < T; ++t) {
            const float * src = padded.data() + static_cast<size_t>(t) * hop;
            for (int n = 0; n < n_fft; ++n) {
                re[static_cast<size_t>(n)] = src[n] * impl_->fft.hann[static_cast<size_t>(n)];
                im[static_cast<size_t>(n)] = 0.0f;
            }
            impl_->fft.transform(re.data(), im.data(), false);
            std::memcpy(spec_re.data() + static_cast<size_t>(t) * n_bins, re.data(), static_cast<size_t>(n_bins) * sizeof(float));
            std::memcpy(spec_im.data() + static_cast<size_t>(t) * n_bins, im.data(), static_cast<size_t>(n_bins) * sizeof(float));
        }
    }

    // 3. Band-Split Encoder -> feat [512, T, 46] + band_embedding + lookahead_embedding
    std::vector<float> feat;
    impl_->encode_frames(spec_re.data(), spec_im.data(), T, feat);
    const auto t2 = std::chrono::steady_clock::now();

    // 4. 7 Alternating Dual-Path Transformer & Mamba Blocks
    double mamba_scan_ms = 0.0;
    for (size_t b = 0; b < impl_->blocks.size(); ++b) {
        if (impl_->blocks[b].is_mamba) {
            impl_->run_mamba_block(impl_->blocks[b], feat, T, B, mamba_scan_ms);
        } else {
            impl_->run_attn_block(impl_->blocks[b], feat, T, B);
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    // 5. Batched Denoise Decoder Stage 1 on GPU + Per-Band Stage 2 + read_ahead + Complex Mask & Residual + iSTFT
    impl_->run_decoder_stage1(feat, T, B);
    std::vector<float> clean48 = impl_->decode_stage2_and_istft(
        feat.data(), /*frame_major=*/false, spec_re.data(), spec_im.data(), wav48.data(), N, T);
    const auto t4 = std::chrono::steady_clock::now();

    // 6. Resample 48 kHz back to original sample_rate (exact length = audio_mono.size())
    std::vector<float> clean = (sample_rate == c.sample_rate)
        ? std::move(clean48)
        : HiggsCodecEncoder::resample_sinc(clean48, c.sample_rate, sample_rate, false);
    if (clean.size() != audio_mono.size()) {
        clean.resize(audio_mono.size(), 0.0f);
    }
    const auto t5 = std::chrono::steady_clock::now();

    if (stats) {
        stats->resample_ms = std::chrono::duration<double, std::milli>((t1 - t0) + (t5 - t4)).count();
        stats->stft_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        stats->backbone_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        stats->mamba_ms    = mamba_scan_ms;
        stats->decode_ms   = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stats->total_ms    = std::chrono::duration<double, std::milli>(t5 - t0).count();
        stats->audio_s     = static_cast<double>(audio_mono.size()) / static_cast<double>(sample_rate);
        stats->n_frames    = T;
    }
    return clean;
}

std::vector<int16_t> VoiceIsolatorModel::isolate_pcm16(
    std::span<const int16_t> pcm16,
    int                      sample_rate,
    float                    blend_strength,
    VoiceIsolatorStats *     stats) {
    if (pcm16.empty()) return {};
    std::vector<float> f_in(pcm16.size());
    for (size_t i = 0; i < pcm16.size(); ++i) {
        f_in[i] = static_cast<float>(pcm16[i]) / 32768.0f;
    }
    const auto f_clean = isolate(f_in, sample_rate, stats);
    std::vector<int16_t> clean_pcm(f_clean.size());
    for (size_t i = 0; i < f_clean.size(); ++i) {
        const float clamped = std::max(-1.0f, std::min(1.0f, f_clean[i]));
        clean_pcm[i] = static_cast<int16_t>(std::lround(clamped * 32767.0f));
    }
    if (blend_strength <= 0.0f) {
        return std::vector<int16_t>(pcm16.begin(), pcm16.end());
    }
    if (blend_strength >= 1.0f) {
        return clean_pcm;
    }
    return dsp::phase_preserving_stft_blend(pcm16, clean_pcm, blend_strength);
}

void VoiceIsolatorModel::stream_reset() {
    if (!impl_) return;
    const auto & c = impl_->cfg;
    const int B = static_cast<int>(c.band_edges.size());
    const int H = c.num_heads;
    const int C = c.width * c.mamba_expand;
    const int K = c.mamba_conv;
    const int S = c.mamba_state;

    impl_->s_attn_caches.resize(impl_->blocks.size());
    impl_->s_mamba_caches.resize(impl_->blocks.size());
    for (size_t b = 0; b < impl_->blocks.size(); ++b) {
        if (impl_->blocks[b].is_mamba) {
            impl_->s_mamba_caches[b].reset(K, C, B, S);
        } else {
            impl_->s_attn_caches[b].reset(B * H);
        }
    }
    impl_->s_raw_pcm16.clear();
    impl_->s_in16_f32.clear();
    impl_->s_resamp_done_16k   = 0;
    impl_->s_wav48.clear();
    impl_->s_padded48.clear();
    impl_->s_left_padded       = false;
    impl_->s_frames_done       = 0;
    impl_->s_spec_re.clear();
    impl_->s_spec_im.clear();
    impl_->s_dec1_bt.clear();
    impl_->s_dec2_frames_done  = 0;
    impl_->s_ola_out.clear();
    impl_->s_ola_wsum.clear();
    impl_->s_clean48_done      = 0;
    impl_->s_clean48.clear();
    impl_->s_down3_done_16k    = 0;
    impl_->s_clean16_pcm.clear();
    impl_->s_accum_resamp_ms   = 0.0;
    impl_->s_accum_stft_ms     = 0.0;
    impl_->s_accum_backbone_ms = 0.0;
    impl_->s_accum_mamba_ms    = 0.0;
    impl_->s_accum_dec1_ms     = 0.0;
    impl_->s_accum_dec2_ms     = 0.0;
}

void VoiceIsolatorModel::stream_push_pcm16(std::span<const int16_t> pcm16_16k) {
    if (!is_loaded() || pcm16_16k.empty()) return;

    const size_t old_sz = impl_->s_raw_pcm16.size();
    impl_->s_raw_pcm16.insert(impl_->s_raw_pcm16.end(), pcm16_16k.begin(), pcm16_16k.end());
    impl_->s_in16_f32.resize(impl_->s_raw_pcm16.size());
    for (size_t i = old_sz; i < impl_->s_raw_pcm16.size(); ++i) {
        impl_->s_in16_f32[i] = static_cast<float>(impl_->s_raw_pcm16[i]) / 32768.0f;
    }

    // Hold back `up3_width + 1` samples (0.5 ms) so incremental 3x Hann-sinc upsampling is bit-exact!
    const size_t hold = static_cast<size_t>(impl_->up3_width + 1);
    if (impl_->s_in16_f32.size() <= hold) return;
    impl_->upsample_16k_to_48k_until(impl_->s_in16_f32.size() - hold);

    if (!impl_->s_left_padded) return;
    const auto & c = impl_->cfg;
    const size_t n_fft = static_cast<size_t>(c.n_fft);
    const size_t hop   = static_cast<size_t>(c.hop_length);
    if (impl_->s_padded48.size() < n_fft) return;

    int chunk_frames = 16; // 160 ms chunks (hits CoopMat1 16x16 tile cleanly, ~114 ms EOS latency!)
    if (const char * env = std::getenv("GGML_ARIFI_ISOLATOR_CHUNK_FRAMES")) {
        const int v = std::atoi(env);
        if (v >= 4 && v <= 200) chunk_frames = v;
    }

    const int avail = static_cast<int>((impl_->s_padded48.size() - n_fft) / hop) + 1;
    const int pending = avail - impl_->s_frames_done;
    if (pending >= chunk_frames) {
        impl_->process_stream_frames(pending);
    }
}

std::vector<int16_t> VoiceIsolatorModel::stream_finish_pcm16(
    float                blend_strength,
    VoiceIsolatorStats * stats) {
    if (!is_loaded()) throw std::runtime_error("VoiceIsolatorModel::stream_finish_pcm16 called before load()");
    if (impl_->s_raw_pcm16.empty()) return {};

    const auto t0 = std::chrono::steady_clock::now();
    const auto & c = impl_->cfg;
    const int n_fft = c.n_fft;
    const int hop   = c.hop_length;
    const int pad   = n_fft / 2;

    // 1. Flush remaining held-back 16 kHz samples -> 48 kHz
    impl_->upsample_16k_to_48k_until(impl_->s_in16_f32.size());
    const int N     = static_cast<int>(impl_->s_wav48.size());
    const int N_pad = N + 2 * pad;

    if (!impl_->s_left_padded) {
        impl_->s_padded48.assign(static_cast<size_t>(N_pad), 0.0f);
        std::memcpy(impl_->s_padded48.data() + pad, impl_->s_wav48.data(), static_cast<size_t>(N) * sizeof(float));
        if (N > pad) {
            for (int i = 0; i < pad; ++i) {
                impl_->s_padded48[static_cast<size_t>(pad - 1 - i)] = impl_->s_wav48[static_cast<size_t>(i + 1)];
                impl_->s_padded48[static_cast<size_t>(pad + N + i)] = impl_->s_wav48[static_cast<size_t>(N - 2 - i)];
            }
        }
        impl_->s_left_padded = true;
    } else {
        impl_->s_padded48.resize(static_cast<size_t>(N_pad), 0.0f);
        if (N > pad) {
            for (int i = 0; i < pad; ++i) {
                impl_->s_padded48[static_cast<size_t>(pad + N + i)] = impl_->s_wav48[static_cast<size_t>(N - 2 - i)];
            }
        }
    }

    // 2. Process final remaining tail frames (typically 1..16 frames -> O(1) EOS regardless of clip length!)
    const double bb_before    = impl_->s_accum_backbone_ms;
    const double mamba_before = impl_->s_accum_mamba_ms;
    const double stft_before  = impl_->s_accum_stft_ms;
    const double dec1_before  = impl_->s_accum_dec1_ms;
    const double dec2_before  = impl_->s_accum_dec2_ms;

    const int T_total = (N_pad - n_fft) / hop + 1;
    if (T_total > impl_->s_frames_done) {
        impl_->process_stream_frames(T_total - impl_->s_frames_done);
    }

    // 3. Flush ONLY the final tail frames of Stage-2 decoder + iSTFT + 48k->16k downsample!
    impl_->decode_stream_frames_until(T_total, T_total, /*flush_tail=*/true);
    const auto td1 = std::chrono::steady_clock::now();

    std::vector<int16_t> result;
    if (blend_strength <= 0.0f) {
        result = impl_->s_raw_pcm16;
    } else if (blend_strength >= 1.0f) {
        result = std::move(impl_->s_clean16_pcm);
    } else {
        result = dsp::phase_preserving_stft_blend(impl_->s_raw_pcm16, impl_->s_clean16_pcm, blend_strength);
    }
    const auto t_end = std::chrono::steady_clock::now();

    if (stats) {
        stats->stft_ms     = impl_->s_accum_stft_ms - stft_before;
        stats->backbone_ms = impl_->s_accum_backbone_ms - bb_before;
        stats->mamba_ms    = impl_->s_accum_mamba_ms - mamba_before;
        stats->decode_ms   = (impl_->s_accum_dec1_ms - dec1_before) +
                             (impl_->s_accum_dec2_ms - dec2_before);
        stats->resample_ms = std::chrono::duration<double, std::milli>(t_end - td1).count();
        stats->total_ms    = std::chrono::duration<double, std::milli>(t_end - t0).count();
        stats->audio_s     = static_cast<double>(impl_->s_raw_pcm16.size()) / 16000.0;
        stats->n_frames    = T_total;
    }

    stream_reset();
    return result;
}

} // namespace llama_voice
