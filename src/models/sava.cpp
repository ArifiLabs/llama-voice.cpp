#include "llama_voice/sava.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

constexpr double kPiD = 3.1415926535897932384626433832795;
constexpr float  kNoSpeechLogit = -30.0f;

bool sava_simd_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_ARIFI_SAVA_SIMD");
        if (!env || !*env) return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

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

std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

inline float sigmoid_f(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f(float x) noexcept {
    return x * sigmoid_f(x);
}

inline float softplus_f(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

// -----------------------------------------------------------------------------
// Compact Weight Matrix (F32, F16, or unpacked Q8_0 for 4-row-tiled SIMD GEMV)
// -----------------------------------------------------------------------------

struct QuantVecQ8 {
    static constexpr int kMaxCols   = 4096;
    static constexpr int kMaxBlocks = kMaxCols / 32;
    int     n_blocks = 0;
    float   scales[kMaxBlocks];
    int32_t blk_sums[kMaxBlocks];
    alignas(64) int8_t qs[kMaxCols];
};

enum class MatKind {
    None,
    F32,
    F16,
    Q8_0,
};

struct WeightMat {
    MatKind kind = MatKind::None;
    int     rows = 0;
    int     cols = 0;

    std::vector<float>    f32;
    std::vector<uint16_t> f16;
    std::vector<float>    q8_scales; // [rows * (cols / 32)]
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    std::vector<uint8_t>  q8_u8;     // [rows * cols], biased +128 for vpdpbusd
#else
    std::vector<int8_t>   q8_qs;     // [rows * cols]
#endif

    size_t byte_size() const noexcept {
        size_t n = f32.size() * sizeof(float)
                 + f16.size() * sizeof(uint16_t)
                 + q8_scales.size() * sizeof(float);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        n += q8_u8.size();
#else
        n += q8_qs.size();
#endif
        return n;
    }
};

inline void quantize_vec_q8(const float * x, int cols, QuantVecQ8 & q, bool use_simd) noexcept {
    const int nb = cols >> 5;
    q.n_blocks = nb;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (use_simd) {
        const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512i v_lo = _mm512_set1_epi32(-127);
        const __m512i v_hi = _mm512_set1_epi32(127);
        for (int b = 0; b < nb; ++b) {
            const float * xb = x + (b << 5);
            const __m512 v0 = _mm512_loadu_ps(xb);
            const __m512 v1 = _mm512_loadu_ps(xb + 16);
            const __m512 vm = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
            const float amax = _mm512_reduce_max_ps(vm);
            const float d     = amax * (1.0f / 127.0f);
            const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            q.scales[b] = d;
            const __m512 vinv = _mm512_set1_ps(inv_d);
            const __m512i i0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)), v_lo), v_hi);
            const __m512i i1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv)), v_lo), v_hi);
            q.blk_sums[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
            int8_t * dst = q.qs + (b << 5);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst),      _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16), _mm512_cvtepi32_epi8(i1));
        }
        return;
    }
#else
    (void) use_simd;
#endif
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        q.scales[b] = d;
        int8_t * dst = q.qs + (b << 5);
        int32_t bsum = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = std::clamp(static_cast<int>(std::lrintf(xb[i] * inv_d)), -127, 127);
            dst[i] = static_cast<int8_t>(v);
            bsum  += v;
        }
        q.blk_sums[b] = bsum;
    }
}

inline float dot_f32(const float * a, const float * b, int n, bool use_simd) noexcept {
    if (use_simd) {
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 32 <= n; i += 32) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
        }
        for (; i + 16 <= n; i += 16) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        for (; i + 8 <= n; i += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        const __m128 lo = _mm256_castps256_ps128(acc0);
        const __m128 hi = _mm256_extractf128_ps(acc0, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#elif defined(__ARM_NEON)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            acc0 = vmlaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
            acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        }
        for (; i + 4 <= n; i += 4) {
            acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        }
        float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#endif
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float dot_f16_f32(const uint16_t * w, const float * x, int n, bool use_simd) noexcept {
    if (use_simd) {
#if defined(__AVX512F__) && defined(__F16C__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 32 <= n; i += 32) {
            const __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i)));
            const __m512 w1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i + 16)));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i),      acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + i + 16), acc1);
        }
        for (; i + 16 <= n; i += 16) {
            const __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + i)));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), acc0);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; i < n; ++i) sum += ggml_fp16_to_fp32(w[i]) * x[i];
        return sum;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i)));
            const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i + 8)));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i),     acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
        }
        for (; i + 8 <= n; i += 8) {
            const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + i)));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        const __m128 lo = _mm256_castps256_ps128(acc0);
        const __m128 hi = _mm256_extractf128_ps(acc0, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        for (; i < n; ++i) sum += ggml_fp16_to_fp32(w[i]) * x[i];
        return sum;
#endif
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += ggml_fp16_to_fp32(w[i]) * x[i];
    return sum;
}

inline void matvec_q8(const WeightMat & w, const QuantVecQ8 & qx, const float * bias, float * y,
                      bool use_simd, bool add) noexcept {
    const int nrows = w.rows;
    const int nb    = qx.n_blocks;
    const float * xs  = qx.scales;
    const int8_t * xq = qx.qs;
    int r = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    if (use_simd) {
        const int32_t * xbs = qx.blk_sums;
        const size_t stride_w = static_cast<size_t>(w.cols);
        const size_t stride_s = static_cast<size_t>(nb);
        const __m512i z512 = _mm512_setzero_si512();
        for (; r < nrows; ++r) {
            const uint8_t * wu = w.q8_u8.data() + static_cast<size_t>(r) * stride_w;
            const float   * ws = w.q8_scales.data() + static_cast<size_t>(r) * stride_s;
            float total = bias ? bias[r] : 0.0f;
            int b = 0;
            for (; b + 1 < nb; b += 2) {
                const int off = b << 5;
                const __m512i p = _mm512_dpbusd_epi32(
                    z512,
                    _mm512_loadu_si512(reinterpret_cast<const void *>(wu + off)),
                    _mm512_loadu_si512(reinterpret_cast<const void *>(xq + off)));
                const __m256i lo = _mm512_castsi512_si256(p);
                const __m256i hi = _mm512_extracti64x4_epi64(p, 1);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(2, 3, 0, 1)));
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
                s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
                const int32_t d0 = _mm_cvtsi128_si32(s0) - (xbs[b] << 7);
                const int32_t d1 = _mm_cvtsi128_si32(s1) - (xbs[b + 1] << 7);
                total += static_cast<float>(d0) * (ws[b] * xs[b]) + static_cast<float>(d1) * (ws[b + 1] * xs[b + 1]);
            }
            for (; b < nb; ++b) {
                const int off = b << 5;
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wu + off)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + off)));
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(2, 3, 0, 1)));
                const int32_t d0 = _mm_cvtsi128_si32(s0) - (xbs[b] << 7);
                total += static_cast<float>(d0) * (ws[b] * xs[b]);
            }
            y[r] = add ? (y[r] + total) : total;
        }
        return;
    }
    for (; r < nrows; ++r) {
        const uint8_t * wu = w.q8_u8.data() + static_cast<size_t>(r) * static_cast<size_t>(w.cols);
        const float   * ws = w.q8_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(nb);
        float total = bias ? bias[r] : 0.0f;
        for (int b = 0; b < nb; ++b) {
            int32_t acc = 0;
            const int off = b << 5;
            for (int i = 0; i < 32; ++i) acc += (static_cast<int32_t>(wu[off + i]) - 128) * static_cast<int32_t>(xq[off + i]);
            total += static_cast<float>(acc) * (ws[b] * xs[b]);
        }
        y[r] = add ? (y[r] + total) : total;
    }
#else
#if defined(__AVX2__) && defined(__FMA__)
    if (use_simd) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t stride_w = static_cast<size_t>(w.cols);
        const size_t stride_s = static_cast<size_t>(nb);
        for (; r + 4 <= nrows; r += 4) {
            const size_t rb = static_cast<size_t>(r);
            const int8_t * w0 = w.q8_qs.data() + (rb + 0) * stride_w;
            const int8_t * w1 = w.q8_qs.data() + (rb + 1) * stride_w;
            const int8_t * w2 = w.q8_qs.data() + (rb + 2) * stride_w;
            const int8_t * w3 = w.q8_qs.data() + (rb + 3) * stride_w;
            const float * s0 = w.q8_scales.data() + (rb + 0) * stride_s;
            const float * s1 = w.q8_scales.data() + (rb + 1) * stride_s;
            const float * s2 = w.q8_scales.data() + (rb + 2) * stride_s;
            const float * s3 = w.q8_scales.data() + (rb + 3) * stride_s;
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int off = b << 5;
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + off));
                const __m256i ax = _mm256_abs_epi8(vx);
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0 + off)), vx)), ones16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1 + off)), vx)), ones16);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w2 + off)), vx)), ones16);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w3 + off)), vx)), ones16);
                const __m256i h01   = _mm256_hadd_epi32(p0, p1);
                const __m256i h23   = _mm256_hadd_epi32(p2, p3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i sum4  = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
                const __m128  ws4   = _mm_set_ps(s3[b], s2[b], s1[b], s0[b]);
                const __m128  sc4   = _mm_mul_ps(ws4, _mm_set1_ps(xs[b]));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), sc4, acc);
            }
            if (bias) acc = _mm_add_ps(acc, _mm_loadu_ps(bias + r));
            if (add)  acc = _mm_add_ps(acc, _mm_loadu_ps(y + r));
            _mm_storeu_ps(y + r, acc);
        }
    }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (use_simd) {
        const size_t stride_w = static_cast<size_t>(w.cols);
        const size_t stride_s = static_cast<size_t>(nb);
        for (; r < nrows; ++r) {
            const int8_t * w0 = w.q8_qs.data() + static_cast<size_t>(r) * stride_w;
            const float  * s0 = w.q8_scales.data() + static_cast<size_t>(r) * stride_s;
            float total = bias ? bias[r] : 0.0f;
            for (int b = 0; b < nb; ++b) {
                const int off = b << 5;
                int32x4_t acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, vld1q_s8(w0 + off),      vld1q_s8(xq + off));
                acc = vdotq_s32(acc, vld1q_s8(w0 + off + 16), vld1q_s8(xq + off + 16));
                total += static_cast<float>(vaddvq_s32(acc)) * (s0[b] * xs[b]);
            }
            y[r] = add ? (y[r] + total) : total;
        }
        return;
    }
#endif
    (void) use_simd;
    for (; r < nrows; ++r) {
        const int8_t * wq = w.q8_qs.data() + static_cast<size_t>(r) * static_cast<size_t>(w.cols);
        const float  * ws = w.q8_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(nb);
        float total = bias ? bias[r] : 0.0f;
        for (int b = 0; b < nb; ++b) {
            int32_t acc = 0;
            const int off = b << 5;
            for (int i = 0; i < 32; ++i) acc += static_cast<int32_t>(wq[off + i]) * static_cast<int32_t>(xq[off + i]);
            total += static_cast<float>(acc) * (ws[b] * xs[b]);
        }
        y[r] = add ? (y[r] + total) : total;
    }
#endif
}

inline void linear_vec(const WeightMat & w, const float * x, const float * bias, float * y,
                       QuantVecQ8 & qtmp, bool use_simd, bool add = false) noexcept {
    if (w.kind == MatKind::Q8_0) {
        quantize_vec_q8(x, w.cols, qtmp, use_simd);
        matvec_q8(w, qtmp, bias, y, use_simd, add);
    } else if (w.kind == MatKind::F16) {
        const size_t cols = static_cast<size_t>(w.cols);
        for (int r = 0; r < w.rows; ++r) {
            float v = dot_f16_f32(w.f16.data() + static_cast<size_t>(r) * cols, x, w.cols, use_simd);
            if (bias) v += bias[r];
            y[r] = add ? (y[r] + v) : v;
        }
    } else {
        const size_t cols = static_cast<size_t>(w.cols);
        for (int r = 0; r < w.rows; ++r) {
            float v = dot_f32(w.f32.data() + static_cast<size_t>(r) * cols, x, w.cols, use_simd);
            if (bias) v += bias[r];
            y[r] = add ? (y[r] + v) : v;
        }
    }
}

inline void rms_norm(const float * x, const float * weight, int n, float eps, float * y, bool use_simd) noexcept {
    const float ss = dot_f32(x, x, n, use_simd);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    if (weight) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * weight[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

// -----------------------------------------------------------------------------
// Slaney Mel Filterbank + 400-pt Hann DFT Basis (exact match to mel.py)
// -----------------------------------------------------------------------------

double hertz_to_mel_slaney(double hz) {
    static const double log_step = std::log(6.4) / 27.0;
    if (hz >= 1000.0) return 15.0 + std::log(hz / 1000.0) / log_step;
    return 3.0 * hz / 200.0;
}

double mel_to_hertz_slaney(double mel) {
    static const double log_step = std::log(6.4) / 27.0;
    if (mel >= 15.0) return 1000.0 * std::exp(log_step * (mel - 15.0));
    return 200.0 * mel / 3.0;
}

struct MelTables {
    int n_fft  = 400;
    int n_freq = 201;
    int n_mel  = 128;
    std::vector<float> dft_cos; // [n_freq * n_fft]
    std::vector<float> dft_sin; // [n_freq * n_fft]

    struct SparseBand {
        int                start = 0;
        std::vector<float> weights;
    };
    std::vector<SparseBand> mel_bands; // [n_mel]

    void init(int fft_len, int num_bins, int sample_rate) {
        n_fft  = fft_len;
        n_freq = fft_len / 2 + 1;
        n_mel  = num_bins;

        std::vector<double> win(static_cast<size_t>(n_fft));
        for (int n = 0; n < n_fft; ++n) {
            win[static_cast<size_t>(n)] = 0.5 * (1.0 - std::cos(2.0 * kPiD * static_cast<double>(n) / static_cast<double>(n_fft)));
        }

        dft_cos.resize(static_cast<size_t>(n_freq) * static_cast<size_t>(n_fft));
        dft_sin.resize(static_cast<size_t>(n_freq) * static_cast<size_t>(n_fft));
        for (int b = 0; b < n_freq; ++b) {
            float * c_row = dft_cos.data() + static_cast<size_t>(b) * static_cast<size_t>(n_fft);
            float * s_row = dft_sin.data() + static_cast<size_t>(b) * static_cast<size_t>(n_fft);
            const double freq = -2.0 * kPiD * static_cast<double>(b) / static_cast<double>(n_fft);
            for (int n = 0; n < n_fft; ++n) {
                const double ang = freq * static_cast<double>(n);
                const double w   = win[static_cast<size_t>(n)];
                c_row[n] = static_cast<float>(std::cos(ang) * w);
                s_row[n] = static_cast<float>(std::sin(ang) * w);
            }
        }

        const double max_freq = static_cast<double>(sample_rate) * 0.5;
        std::vector<double> fft_freqs(static_cast<size_t>(n_freq));
        for (int i = 0; i < n_freq; ++i) {
            fft_freqs[static_cast<size_t>(i)] = max_freq * static_cast<double>(i) / static_cast<double>(n_freq - 1);
        }

        const double max_mel = hertz_to_mel_slaney(max_freq);
        std::vector<double> filt_freqs(static_cast<size_t>(n_mel + 2));
        for (int i = 0; i < n_mel + 2; ++i) {
            const double m = max_mel * static_cast<double>(i) / static_cast<double>(n_mel + 1);
            filt_freqs[static_cast<size_t>(i)] = mel_to_hertz_slaney(m);
        }

        mel_bands.assign(static_cast<size_t>(n_mel), SparseBand{});
        for (int m = 0; m < n_mel; ++m) {
            const double f_left  = filt_freqs[static_cast<size_t>(m)];
            const double f_mid   = filt_freqs[static_cast<size_t>(m + 1)];
            const double f_right = filt_freqs[static_cast<size_t>(m + 2)];
            const double d_down  = f_mid - f_left;
            const double d_up    = f_right - f_mid;
            const double norm    = 2.0 / (f_right - f_left);
            int first = -1;
            int last  = -1;
            std::vector<float> dense(static_cast<size_t>(n_freq), 0.0f);
            for (int f = 0; f < n_freq; ++f) {
                const double hz = fft_freqs[static_cast<size_t>(f)];
                const double down = (hz - f_left) / d_down;
                const double up   = (f_right - hz) / d_up;
                const double v = std::max(0.0, std::min(down, up)) * norm;
                if (v > 0.0) {
                    dense[static_cast<size_t>(f)] = static_cast<float>(v);
                    if (first < 0) first = f;
                    last = f;
                }
            }
            if (first >= 0) {
                mel_bands[static_cast<size_t>(m)].start = first;
                mel_bands[static_cast<size_t>(m)].weights.assign(
                    dense.begin() + first, dense.begin() + last + 1);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Model Weights
// -----------------------------------------------------------------------------

struct SwiGluWeights {
    WeightMat w13; // [2 * ffn_size, hidden_size]
    WeightMat w2;  // [hidden_size, ffn_size]

    size_t byte_size() const noexcept { return w13.byte_size() + w2.byte_size(); }
};

struct MambaBlockWeights {
    std::vector<float> mixer_norm;   // [H]
    WeightMat          in_proj;      // [inner + conv_dim + n_heads, H]
    std::vector<float> conv_weight;  // [conv_dim * K]
    std::vector<float> conv_bias;    // [conv_dim]
    std::vector<float> dt_bias;      // [n_heads]
    std::vector<float> neg_exp_a;    // [n_heads] = -exp(a_log)
    std::vector<float> d_skip;       // [n_heads]
    std::vector<float> norm;         // [inner]
    WeightMat          out_proj;     // [H, inner]
    std::vector<float> mlp_norm;     // [H]
    SwiGluWeights      mlp;

    size_t byte_size() const noexcept {
        return in_proj.byte_size() + out_proj.byte_size() + mlp.byte_size()
             + (mixer_norm.size() + conv_weight.size() + conv_bias.size()
                + dt_bias.size() + neg_exp_a.size() + d_skip.size()
                + norm.size() + mlp_norm.size()) * sizeof(float);
    }
};

struct AttnBlockWeights {
    SavaAttnConfig     cfg;
    std::vector<float> attn_norm; // [H]
    WeightMat          qkvr;      // [q_w + 2*kv_w, H]
    WeightMat          wo;        // [H, q_w]
    std::vector<float> q_norm;    // [head_dim]
    std::vector<float> k_norm;    // [head_dim]
    std::vector<float> rope_freqs;// [head_dim / 2]
    std::vector<float> mlp_norm;  // [H]
    SwiGluWeights      mlp;

    size_t byte_size() const noexcept {
        return qkvr.byte_size() + wo.byte_size() + mlp.byte_size()
             + (attn_norm.size() + q_norm.size() + k_norm.size()
                + rope_freqs.size() + mlp_norm.size()) * sizeof(float);
    }
};

struct TrunkBlockWeights {
    bool              is_mamba = true;
    MambaBlockWeights mamba;
    AttnBlockWeights  attn;

    size_t byte_size() const noexcept { return is_mamba ? mamba.byte_size() : attn.byte_size(); }
};

struct BranchWeights {
    WeightMat          down;         // [H_b, in_size]
    AttnBlockWeights   block;
    std::vector<float> out_norm;     // [H_b]
    WeightMat          readout_w;    // [out_size, H_b]
    std::vector<float> readout_b;    // [out_size]

    size_t byte_size() const noexcept {
        return down.byte_size() + block.byte_size() + readout_w.byte_size()
             + (out_norm.size() + readout_b.size()) * sizeof(float);
    }
};

// -----------------------------------------------------------------------------
// GGUF Tensor Reading Helpers
// -----------------------------------------------------------------------------

bool read_tensor_f32(FILE * fp, const gguf_context * ctx, size_t data_off, const std::string & name,
                     std::vector<float> & out, int * out_ne0 = nullptr, int * out_ne1 = nullptr) {
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) {
        std::fprintf(stderr, "[SAVA] Missing tensor: %s\n", name.c_str());
        return false;
    }
    const enum ggml_type tp = gguf_get_tensor_type(ctx, tid);
    const size_t nbytes = gguf_get_tensor_size(ctx, tid);
    const size_t off    = data_off + gguf_get_tensor_offset(ctx, tid);

    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0 && std::fread(raw.data(), 1, nbytes, fp) != nbytes) return false;

    if (tp == GGML_TYPE_F32) {
        const size_t n = nbytes / sizeof(float);
        out.resize(n);
        std::memcpy(out.data(), raw.data(), nbytes);
    } else if (tp == GGML_TYPE_F16) {
        const size_t n = nbytes / sizeof(uint16_t);
        out.resize(n);
        const auto * src = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
    } else {
        std::fprintf(stderr, "[SAVA] Unexpected dtype %d for F32 tensor %s\n", static_cast<int>(tp), name.c_str());
        return false;
    }
    if (out_ne0) *out_ne0 = static_cast<int>(out.size());
    if (out_ne1) *out_ne1 = 1;
    return true;
}

bool read_weight_mat(FILE * fp, const gguf_context * ctx, size_t data_off, const std::string & name,
                     int expected_rows, int expected_cols, WeightMat & mat) {
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) {
        std::fprintf(stderr, "[SAVA] Missing matrix tensor: %s\n", name.c_str());
        return false;
    }
    const enum ggml_type tp = gguf_get_tensor_type(ctx, tid);
    const size_t nbytes = gguf_get_tensor_size(ctx, tid);
    const size_t off    = data_off + gguf_get_tensor_offset(ctx, tid);

    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0 && std::fread(raw.data(), 1, nbytes, fp) != nbytes) return false;

    mat = WeightMat{};
    mat.rows = expected_rows;
    mat.cols = expected_cols;
    const size_t total = static_cast<size_t>(expected_rows) * static_cast<size_t>(expected_cols);

    if (tp == GGML_TYPE_Q8_0) {
        if ((expected_cols % 32) != 0) {
            std::fprintf(stderr, "[SAVA] Q8_0 tensor %s has cols=%d not divisible by 32\n", name.c_str(), expected_cols);
            return false;
        }
        const size_t nb = total / 32u;
        if (nbytes != nb * 34u) {
            std::fprintf(stderr, "[SAVA] Q8_0 size mismatch on %s: got %zu expected %zu\n", name.c_str(), nbytes, nb * 34u);
            return false;
        }
        mat.kind = MatKind::Q8_0;
        mat.q8_scales.resize(nb);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        mat.q8_u8.resize(total);
#else
        mat.q8_qs.resize(total);
#endif
        const uint8_t * src = raw.data();
        for (size_t b = 0; b < nb; ++b) {
            uint16_t d16 = 0;
            std::memcpy(&d16, src, 2);
            mat.q8_scales[b] = ggml_fp16_to_fp32(d16);
            const int8_t * qs = reinterpret_cast<const int8_t *>(src + 2);
            const size_t base = b << 5;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            for (size_t i = 0; i < 32; ++i) {
                mat.q8_u8[base + i] = static_cast<uint8_t>(static_cast<int>(qs[i]) + 128);
            }
#else
            std::memcpy(mat.q8_qs.data() + base, qs, 32);
#endif
            src += 34;
        }
    } else if (tp == GGML_TYPE_F16) {
        if (nbytes != total * sizeof(uint16_t)) {
            std::fprintf(stderr, "[SAVA] F16 size mismatch on %s: got %zu expected %zu\n", name.c_str(), nbytes, total * 2u);
            return false;
        }
        mat.kind = MatKind::F16;
        mat.f16.resize(total);
        std::memcpy(mat.f16.data(), raw.data(), nbytes);
    } else if (tp == GGML_TYPE_F32) {
        if (nbytes != total * sizeof(float)) {
            std::fprintf(stderr, "[SAVA] F32 size mismatch on %s: got %zu expected %zu\n", name.c_str(), nbytes, total * 4u);
            return false;
        }
        mat.kind = MatKind::F32;
        mat.f32.resize(total);
        std::memcpy(mat.f32.data(), raw.data(), nbytes);
    } else {
        std::fprintf(stderr, "[SAVA] Unsupported matrix dtype %d on %s\n", static_cast<int>(tp), name.c_str());
        return false;
    }
    return true;
}

void init_rope_freqs(std::vector<float> & freqs, int head_dim, float theta) {
    const int half = head_dim / 2;
    freqs.resize(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        freqs[static_cast<size_t>(i)] = static_cast<float>(
            std::pow(static_cast<double>(theta), -static_cast<double>(i) / static_cast<double>(half)));
    }
}

bool load_swiglu(FILE * fp, const gguf_context * ctx, size_t data_off, const std::string & prefix,
                 int hidden, int ffn, SwiGluWeights & out) {
    return read_weight_mat(fp, ctx, data_off, prefix + ".w13.weight", 2 * ffn, hidden, out.w13)
        && read_weight_mat(fp, ctx, data_off, prefix + ".w2.weight",  hidden,  ffn,    out.w2);
}

bool load_attn_block(FILE * fp, const gguf_context * ctx, size_t data_off, const std::string & prefix,
                     int hidden, int ffn, const SavaAttnConfig & acfg, AttnBlockWeights & out) {
    out.cfg = acfg;
    const int qw  = acfg.num_heads    * acfg.head_dim;
    const int kvw = acfg.num_kv_heads * acfg.head_dim;
    init_rope_freqs(out.rope_freqs, acfg.head_dim, acfg.rope_theta);
    return read_tensor_f32(fp, ctx, data_off, prefix + ".attn_norm.weight", out.attn_norm)
        && read_weight_mat(fp, ctx, data_off, prefix + ".attention.qkvr.weight", qw + 2 * kvw, hidden, out.qkvr)
        && read_weight_mat(fp, ctx, data_off, prefix + ".attention.wo.weight",   hidden, qw, out.wo)
        && read_tensor_f32(fp, ctx, data_off, prefix + ".attention.q_norm", out.q_norm)
        && read_tensor_f32(fp, ctx, data_off, prefix + ".attention.k_norm", out.k_norm)
        && read_tensor_f32(fp, ctx, data_off, prefix + ".mlp_norm.weight", out.mlp_norm)
        && load_swiglu(fp, ctx, data_off, prefix + ".mlp", hidden, ffn, out.mlp);
}

bool load_mamba_block(FILE * fp, const gguf_context * ctx, size_t data_off, const std::string & prefix,
                      int hidden, int ffn, const SavaMambaConfig & mcfg, MambaBlockWeights & out) {
    const int inner    = mcfg.expand * hidden;
    const int n_heads  = inner / mcfg.head_dim;
    const int bc_width = mcfg.num_groups * mcfg.state_size;
    const int conv_dim = inner + 2 * bc_width;
    std::vector<float> a_log;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer_norm.weight", out.mixer_norm)) return false;
    if (!read_weight_mat(fp, ctx, data_off, prefix + ".mixer.in_proj.weight", inner + conv_dim + n_heads, hidden, out.in_proj)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.conv_weight", out.conv_weight)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.conv_bias", out.conv_bias)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.dt_bias", out.dt_bias)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.a_log", a_log)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.d_skip", out.d_skip)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mixer.norm", out.norm)) return false;
    if (!read_weight_mat(fp, ctx, data_off, prefix + ".mixer.out_proj.weight", hidden, inner, out.out_proj)) return false;
    if (!read_tensor_f32(fp, ctx, data_off, prefix + ".mlp_norm.weight", out.mlp_norm)) return false;
    if (!load_swiglu(fp, ctx, data_off, prefix + ".mlp", hidden, ffn, out.mlp)) return false;
    out.neg_exp_a.resize(a_log.size());
    for (size_t i = 0; i < a_log.size(); ++i) out.neg_exp_a[i] = -std::exp(a_log[i]);
    return true;
}

// -----------------------------------------------------------------------------
// Per-Stream Recurrent / Sliding-Window State
// -----------------------------------------------------------------------------

struct MambaStreamState {
    std::vector<float> conv_tail; // [(K - 1) * conv_dim]
    std::vector<float> ssm;       // [num_heads * head_dim * state_size]
};

struct AttnStreamState {
    // Layout: [num_kv_heads * sliding_window * head_dim] for contiguous key/value sweeps
    std::vector<float> k_cache;
    std::vector<float> v_cache;
    int64_t            offset = 0;
};

} // namespace

// -----------------------------------------------------------------------------
// SavaState::Impl & SavaModel::Impl
// -----------------------------------------------------------------------------

struct SavaState::Impl {
    std::vector<float>            mel_ctx;    // [mel_fft - mel_hop = 240]
    std::vector<float>            mixer_tail; // [(mixer_context_frames - 1) * row_width]
    std::vector<MambaStreamState> mamba_states;
    std::vector<AttnStreamState>  attn_states; // trunk attention blocks
    AttnStreamState               vad_attn;
    AttnStreamState               turn_attn;
    float                         prev_speech = 0.0f;
    int64_t                       frames      = 0;
    bool                          closed      = false;
    std::vector<float>            pending;

    // Reusable per-frame scratch buffers (zero heap allocation inside step_frame)
    std::vector<float> pcm_win;     // [240 + 640 = 880]
    std::vector<float> pow_spec;    // [201]
    std::vector<float> cur_row;     // [513]
    std::vector<float> mix_in;      // [1026]
    std::vector<float> h;           // [512]
    std::vector<float> h_norm;      // [512]
    std::vector<float> m_proj;      // [2320]
    std::vector<float> m_xbc;       // [1280]
    std::vector<float> m_y;         // [1024]
    std::vector<float> mlp_up;      // [4096]
    std::vector<float> mlp_act;     // [2048]
    std::vector<float> qkv;         // [768]
    std::vector<float> attn_scores; // [512]
    std::vector<float> attn_out;    // [512]
    std::vector<float> branch_in;   // [576]
    std::vector<float> branch_h;    // [512]
    std::vector<float> branch_out;  // [512]
    QuantVecQ8         qtmp;
};

SavaState::SavaState() : impl(std::make_unique<Impl>()) {}
SavaState::~SavaState() = default;
SavaState::SavaState(SavaState &&) noexcept = default;
SavaState & SavaState::operator=(SavaState &&) noexcept = default;

int64_t SavaState::frames() const noexcept { return impl ? impl->frames : 0; }
bool    SavaState::closed() const noexcept { return impl ? impl->closed : false; }

struct SavaModel::Impl {
    bool        loaded       = false;
    int         n_threads    = 1;
    std::string quant_mode   = "q8_0";
    size_t      total_bytes  = 0;
    SavaConfig  cfg;
    MelTables   mel;

    // Weights
    WeightMat          mixer_proj; // [H, context * (mel_width + 1)]
    std::vector<float> mixer_norm; // [H]

    std::vector<TrunkBlockWeights> trunk;
    std::vector<float>             final_norm; // [H]

    std::vector<float> vad_norm;      // [H]
    BranchWeights      vad_branch;
    WeightMat          vad_la_w;      // [1, H_vad]
    std::vector<float> vad_la_b;      // [1]

    std::vector<float> turn_norm;     // [H]
    std::vector<float> vad_embed_w;   // [vad_embed_size]
    std::vector<float> vad_embed_b;   // [vad_embed_size]
    BranchWeights      turn_branch;

    int row_width() const noexcept {
        return cfg.mel_bins * (cfg.frame_samples / cfg.mel_hop) + 1;
    }

    void run_swiglu(const SwiGluWeights & w, const float * x_norm, float * residual,
                    SavaState::Impl & st, bool use_simd) const noexcept {
        const int ffn = w.w2.cols;
        linear_vec(w.w13, x_norm, nullptr, st.mlp_up.data(), st.qtmp, use_simd, false);
        const float * gate = st.mlp_up.data();
        const float * up   = st.mlp_up.data() + ffn;
        for (int i = 0; i < ffn; ++i) {
            st.mlp_act[static_cast<size_t>(i)] = silu_f(gate[i]) * up[i];
        }
        linear_vec(w.w2, st.mlp_act.data(), nullptr, residual, st.qtmp, use_simd, true);
    }

    void run_mamba_block(const MambaBlockWeights & bw, float * x,
                         MambaStreamState & ms, SavaState::Impl & st, bool use_simd) const noexcept {
        const int H        = cfg.hidden_size;
        const int inner    = cfg.mamba.expand * H;
        const int hd       = cfg.mamba.head_dim;
        const int n_heads  = inner / hd;
        const int state_n  = cfg.mamba.state_size;
        const int n_groups = cfg.mamba.num_groups;
        const int bc_w     = n_groups * state_n;
        const int conv_dim = inner + 2 * bc_w;
        const int K        = cfg.mamba.conv_kernel;

        rms_norm(x, bw.mixer_norm.data(), H, cfg.rms_eps, st.h_norm.data(), use_simd);
        linear_vec(bw.in_proj, st.h_norm.data(), nullptr, st.m_proj.data(), st.qtmp, use_simd, false);

        const float * z       = st.m_proj.data();
        const float * xbc_raw = st.m_proj.data() + inner;
        const float * dt_raw  = st.m_proj.data() + inner + conv_dim;

        // Causal depthwise conv (K=4) + bias + SiLU, updating conv_tail in place
        const float * cw = bw.conv_weight.data();
        const float * cb = bw.conv_bias.data();
        float * tail = ms.conv_tail.data();
        float * xbc  = st.m_xbc.data();
        if (K == 4) {
            float * t0 = tail;
            float * t1 = tail + conv_dim;
            float * t2 = tail + 2 * conv_dim;
            for (int c = 0; c < conv_dim; ++c) {
                const float * wc = cw + c * 4;
                const float xr = xbc_raw[c];
                const float v  = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * xr + cb[c];
                xbc[c] = silu_f(v);
                t0[c] = t1[c];
                t1[c] = t2[c];
                t2[c] = xr;
            }
        } else {
            for (int c = 0; c < conv_dim; ++c) {
                const float * wc = cw + c * K;
                float v = cb[c];
                for (int k = 0; k < K - 1; ++k) v += wc[k] * tail[k * conv_dim + c];
                v += wc[K - 1] * xbc_raw[c];
                xbc[c] = silu_f(v);
                for (int k = 0; k < K - 2; ++k) tail[k * conv_dim + c] = tail[(k + 1) * conv_dim + c];
                if (K > 1) tail[(K - 2) * conv_dim + c] = xbc_raw[c];
            }
        }

        const float * xs = xbc;
        const float * B  = xbc + inner;
        const float * C  = xbc + inner + bc_w;
        const int heads_per_group = n_heads / n_groups;
        float * y = st.m_y.data();

        for (int h = 0; h < n_heads; ++h) {
            const float dt    = softplus_f(dt_raw[h] + bw.dt_bias[static_cast<size_t>(h)]);
            const float decay = std::exp(dt * bw.neg_exp_a[static_cast<size_t>(h)]);
            const float dskip = bw.d_skip[static_cast<size_t>(h)];
            const int   g     = h / heads_per_group;
            const float * bg  = B + g * state_n;
            const float * cg  = C + g * state_n;

            float * ssm_h = ms.ssm.data() + static_cast<size_t>(h) * static_cast<size_t>(hd * state_n);
            const float * xs_h = xs + h * hd;
            const float * z_h  = z  + h * hd;
            float * y_h        = y  + h * hd;

            for (int p = 0; p < hd; ++p) {
                const float xval = xs_h[p];
                const float u    = xval * dt;
                float * srow     = ssm_h + static_cast<size_t>(p) * static_cast<size_t>(state_n);
                float acc = 0.0f;
                if (use_simd) {
#if defined(__AVX512F__)
                    const __m512 vd = _mm512_set1_ps(decay);
                    const __m512 vu = _mm512_set1_ps(u);
                    __m512 vacc = _mm512_setzero_ps();
                    for (int n = 0; n < state_n; n += 16) {
                        __m512 vs = _mm512_fmadd_ps(_mm512_loadu_ps(srow + n), vd, _mm512_mul_ps(vu, _mm512_loadu_ps(bg + n)));
                        _mm512_storeu_ps(srow + n, vs);
                        vacc = _mm512_fmadd_ps(vs, _mm512_loadu_ps(cg + n), vacc);
                    }
                    acc = _mm512_reduce_add_ps(vacc);
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vd = _mm256_set1_ps(decay);
                    const __m256 vu = _mm256_set1_ps(u);
                    __m256 vacc = _mm256_setzero_ps();
                    for (int n = 0; n < state_n; n += 8) {
                        __m256 vs = _mm256_fmadd_ps(_mm256_loadu_ps(srow + n), vd, _mm256_mul_ps(vu, _mm256_loadu_ps(bg + n)));
                        _mm256_storeu_ps(srow + n, vs);
                        vacc = _mm256_fmadd_ps(vs, _mm256_loadu_ps(cg + n), vacc);
                    }
                    const __m128 lo = _mm256_castps256_ps128(vacc);
                    const __m128 hi = _mm256_extractf128_ps(vacc, 1);
                    const __m128 s4 = _mm_add_ps(lo, hi);
                    const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
                    acc = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
#elif defined(__ARM_NEON)
                    const float32x4_t vd = vdupq_n_f32(decay);
                    const float32x4_t vu = vdupq_n_f32(u);
                    float32x4_t vacc = vdupq_n_f32(0.0f);
                    for (int n = 0; n < state_n; n += 4) {
                        float32x4_t vs = vmlaq_f32(vmulq_f32(vld1q_f32(srow + n), vd), vu, vld1q_f32(bg + n));
                        vst1q_f32(srow + n, vs);
                        vacc = vmlaq_f32(vacc, vs, vld1q_f32(cg + n));
                    }
                    acc = vaddvq_f32(vacc);
#else
                    for (int n = 0; n < state_n; ++n) {
                        const float s = srow[n] * decay + u * bg[n];
                        srow[n] = s;
                        acc += s * cg[n];
                    }
#endif
                } else {
                    for (int n = 0; n < state_n; ++n) {
                        const float s = srow[n] * decay + u * bg[n];
                        srow[n] = s;
                        acc += s * cg[n];
                    }
                }
                y_h[p] = (acc + xval * dskip) * silu_f(z_h[p]);
            }
        }

        // Grouped RMSNorm (scale-free per group) followed by mixer.norm weight
        const int gsize = inner / n_groups;
        for (int g = 0; g < n_groups; ++g) {
            float * yg = y + g * gsize;
            rms_norm(yg, bw.norm.data() + g * gsize, gsize, cfg.rms_eps, yg, use_simd);
        }

        linear_vec(bw.out_proj, y, nullptr, x, st.qtmp, use_simd, true);

        rms_norm(x, bw.mlp_norm.data(), H, cfg.rms_eps, st.h_norm.data(), use_simd);
        run_swiglu(bw.mlp, st.h_norm.data(), x, st, use_simd);
    }

    void run_attn_block(const AttnBlockWeights & bw, float * x,
                        AttnStreamState & as, SavaState::Impl & st, bool use_simd) const noexcept {
        const auto & acfg = bw.cfg;
        const int H       = bw.wo.rows;
        const int nq      = acfg.num_heads;
        const int nkv     = acfg.num_kv_heads;
        const int hd      = acfg.head_dim;
        const int half    = hd / 2;
        const int qw      = nq * hd;
        const int kvw     = nkv * hd;
        const int win     = acfg.sliding_window;
        const int group   = nq / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        rms_norm(x, bw.attn_norm.data(), H, cfg.rms_eps, st.h_norm.data(), use_simd);
        linear_vec(bw.qkvr, st.h_norm.data(), nullptr, st.qkv.data(), st.qtmp, use_simd, false);

        float * q_all = st.qkv.data();
        float * k_all = st.qkv.data() + qw;
        float * v_all = st.qkv.data() + qw + kvw;

        const double pos_d = static_cast<double>(as.offset);
        float cos_t[64];
        float sin_t[64];
        for (int i = 0; i < half; ++i) {
            const double ang = pos_d * static_cast<double>(bw.rope_freqs[static_cast<size_t>(i)]);
            cos_t[i] = static_cast<float>(std::cos(ang));
            sin_t[i] = static_cast<float>(std::sin(ang));
        }

        // QK-RMSNorm + rotate-half RoPE
        for (int h = 0; h < nq; ++h) {
            float * qh = q_all + h * hd;
            rms_norm(qh, bw.q_norm.data(), hd, cfg.rms_eps, qh, use_simd);
            for (int i = 0; i < half; ++i) {
                const float x1 = qh[i];
                const float x2 = qh[i + half];
                qh[i]        = x1 * cos_t[i] - x2 * sin_t[i];
                qh[i + half] = x2 * cos_t[i] + x1 * sin_t[i];
            }
        }
        const int slot = static_cast<int>(as.offset % static_cast<int64_t>(win));
        for (int h = 0; h < nkv; ++h) {
            float * kh = k_all + h * hd;
            rms_norm(kh, bw.k_norm.data(), hd, cfg.rms_eps, kh, use_simd);
            for (int i = 0; i < half; ++i) {
                const float x1 = kh[i];
                const float x2 = kh[i + half];
                kh[i]        = x1 * cos_t[i] - x2 * sin_t[i];
                kh[i + half] = x2 * cos_t[i] + x1 * sin_t[i];
            }
            const size_t dst_off = (static_cast<size_t>(h) * static_cast<size_t>(win) + static_cast<size_t>(slot)) * static_cast<size_t>(hd);
            std::memcpy(as.k_cache.data() + dst_off, kh, static_cast<size_t>(hd) * sizeof(float));
            std::memcpy(as.v_cache.data() + dst_off, v_all + h * hd, static_cast<size_t>(hd) * sizeof(float));
        }
        as.offset += 1;
        const int valid_len = static_cast<int>(std::min<int64_t>(as.offset, static_cast<int64_t>(win)));

        // Causal sliding-window GQA over valid ring slots [0..valid_len-1]
        float * scores = st.attn_scores.data();
        float * out    = st.attn_out.data();
        for (int h = 0; h < nq; ++h) {
            const int kvh = h / group;
            const float * qh = q_all + h * hd;
            const float * kc = as.k_cache.data() + static_cast<size_t>(kvh) * static_cast<size_t>(win * hd);
            const float * vc = as.v_cache.data() + static_cast<size_t>(kvh) * static_cast<size_t>(win * hd);

            float max_s = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < valid_len; ++i) {
                const float s = dot_f32(qh, kc + static_cast<size_t>(i * hd), hd, use_simd) * scale;
                scores[i] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int i = 0; i < valid_len; ++i) {
                const float e = std::exp(scores[i] - max_s);
                scores[i] = e;
                sum_e += e;
            }
            const float inv_e = 1.0f / sum_e;

            float * oh = out + h * hd;
            std::memset(oh, 0, static_cast<size_t>(hd) * sizeof(float));
            for (int i = 0; i < valid_len; ++i) {
                const float w = scores[i] * inv_e;
                const float * vi = vc + static_cast<size_t>(i * hd);
                for (int d = 0; d < hd; ++d) oh[d] += w * vi[d];
            }

            // Exclusive Self-Attention (XSA): remove alpha * proj_{v_self}(out)
            if (acfg.xsa) {
                const float * vself = v_all + kvh * hd;
                const float dv  = dot_f32(oh, vself, hd, use_simd);
                const float vv  = std::max(dot_f32(vself, vself, hd, use_simd), 1e-12f);
                const float fac = acfg.xsa_alpha * (dv / vv);
                for (int d = 0; d < hd; ++d) oh[d] -= fac * vself[d];
            }
        }

        linear_vec(bw.wo, out, nullptr, x, st.qtmp, use_simd, true);

        rms_norm(x, bw.mlp_norm.data(), H, cfg.rms_eps, st.h_norm.data(), use_simd);
        run_swiglu(bw.mlp, st.h_norm.data(), x, st, use_simd);
    }

    SavaFrameOut step_frame_impl(const float * pcm_640, SavaState::Impl & st) const noexcept {
        const bool use_simd = sava_simd_enabled();
        const int  ctx_len  = cfg.mel_fft - cfg.mel_hop; // 240
        const int  hops     = cfg.frame_samples / cfg.mel_hop; // 4
        const int  rw       = row_width(); // 513

        // 1. Causal 128-bin Slaney log-mel over 4 hops + frame log RMS
        std::memcpy(st.pcm_win.data(), st.mel_ctx.data(), static_cast<size_t>(ctx_len) * sizeof(float));
        std::memcpy(st.pcm_win.data() + ctx_len, pcm_640, static_cast<size_t>(cfg.frame_samples) * sizeof(float));
        std::memcpy(st.mel_ctx.data(), pcm_640 + (cfg.frame_samples - ctx_len), static_cast<size_t>(ctx_len) * sizeof(float));

        for (int hop = 0; hop < hops; ++hop) {
            const float * win = st.pcm_win.data() + hop * cfg.mel_hop;
            for (int f = 0; f < mel.n_freq; ++f) {
                const size_t off = static_cast<size_t>(f) * static_cast<size_t>(mel.n_fft);
                const float re = dot_f32(win, mel.dft_cos.data() + off, mel.n_fft, use_simd);
                const float im = dot_f32(win, mel.dft_sin.data() + off, mel.n_fft, use_simd);
                st.pow_spec[static_cast<size_t>(f)] = re * re + im * im;
            }
            float * dst_mel = st.cur_row.data() + hop * cfg.mel_bins;
            for (int m = 0; m < cfg.mel_bins; ++m) {
                const auto & band = mel.mel_bands[static_cast<size_t>(m)];
                float acc = 0.0f;
                const float * ps = st.pow_spec.data() + band.start;
                const size_t bw  = band.weights.size();
                for (size_t k = 0; k < bw; ++k) acc += ps[k] * band.weights[k];
                const float clamped = (acc > 1e-10f) ? acc : 1e-10f;
                dst_mel[m] = (std::log10(clamped) + 4.0f) * 0.25f;
            }
        }
        const float ss_pcm = dot_f32(pcm_640, pcm_640, cfg.frame_samples, use_simd);
        const float rms    = std::sqrt(ss_pcm / static_cast<float>(cfg.frame_samples));
        st.cur_row[static_cast<size_t>(rw - 1)] = std::log(std::max(rms, cfg.log_energy_floor));

        // 2. FrameMixer: concat [mixer_tail, cur_row] -> projection -> RMSNorm
        const int n_ctx = cfg.mixer_context_frames;
        if (n_ctx > 1) {
            const size_t tail_len = static_cast<size_t>((n_ctx - 1) * rw);
            std::memcpy(st.mix_in.data(), st.mixer_tail.data(), tail_len * sizeof(float));
            std::memcpy(st.mix_in.data() + tail_len, st.cur_row.data(), static_cast<size_t>(rw) * sizeof(float));
            if (n_ctx > 2) {
                std::memmove(st.mixer_tail.data(), st.mixer_tail.data() + rw,
                             static_cast<size_t>((n_ctx - 2) * rw) * sizeof(float));
            }
            std::memcpy(st.mixer_tail.data() + static_cast<size_t>((n_ctx - 2) * rw),
                        st.cur_row.data(), static_cast<size_t>(rw) * sizeof(float));
        } else {
            std::memcpy(st.mix_in.data(), st.cur_row.data(), static_cast<size_t>(rw) * sizeof(float));
        }
        linear_vec(mixer_proj, st.mix_in.data(), nullptr, st.h.data(), st.qtmp, use_simd, false);
        rms_norm(st.h.data(), mixer_norm.data(), cfg.hidden_size, cfg.rms_eps, st.h.data(), use_simd);

        // 3. Trunk blocks (3x Mamba-2 + 1x XSA Sliding-Window GQA)
        size_t m_idx = 0;
        size_t a_idx = 0;
        for (const auto & blk : trunk) {
            if (blk.is_mamba) {
                run_mamba_block(blk.mamba, st.h.data(), st.mamba_states[m_idx++], st, use_simd);
            } else {
                run_attn_block(blk.attn, st.h.data(), st.attn_states[a_idx++], st, use_simd);
            }
        }
        rms_norm(st.h.data(), final_norm.data(), cfg.hidden_size, cfg.rms_eps, st.h.data(), use_simd);

        // 4. VAD Branch (on-time + lookahead speech logits)
        rms_norm(st.h.data(), vad_norm.data(), cfg.hidden_size, cfg.rms_eps, st.branch_in.data(), use_simd);
        linear_vec(vad_branch.down, st.branch_in.data(), nullptr, st.branch_h.data(), st.qtmp, use_simd, false);
        run_attn_block(vad_branch.block, st.branch_h.data(), st.vad_attn, st, use_simd);
        rms_norm(st.branch_h.data(), vad_branch.out_norm.data(), cfg.vad_hidden_size, cfg.rms_eps, st.branch_out.data(), use_simd);

        float speech_buf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        linear_vec(vad_branch.readout_w, st.branch_out.data(), vad_branch.readout_b.data(), speech_buf, st.qtmp, use_simd, false);
        const float speech_ontime = sigmoid_f(speech_buf[0]);

        float speech_la = speech_ontime;
        if (cfg.lookahead_frames > 0) {
            if (st.frames < static_cast<int64_t>(cfg.lookahead_frames)) {
                speech_la = sigmoid_f(kNoSpeechLogit);
            } else {
                float la_buf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                linear_vec(vad_la_w, st.branch_out.data(), vad_la_b.data(), la_buf, st.qtmp, use_simd, false);
                speech_la = sigmoid_f(la_buf[0]);
            }
        }

        // 5. Turn Branch (conditioned on previous frame's on-time speech probability)
        rms_norm(st.h.data(), turn_norm.data(), cfg.hidden_size, cfg.rms_eps, st.branch_in.data(), use_simd);
        for (int j = 0; j < cfg.vad_embed_size; ++j) {
            st.branch_in[static_cast<size_t>(cfg.hidden_size + j)] =
                vad_embed_w[static_cast<size_t>(j)] * st.prev_speech + vad_embed_b[static_cast<size_t>(j)];
        }
        linear_vec(turn_branch.down, st.branch_in.data(), nullptr, st.branch_h.data(), st.qtmp, use_simd, false);
        run_attn_block(turn_branch.block, st.branch_h.data(), st.turn_attn, st, use_simd);
        rms_norm(st.branch_h.data(), turn_branch.out_norm.data(), cfg.turn_hidden_size, cfg.rms_eps, st.branch_out.data(), use_simd);

        std::array<float, 4> turn_logits = {0.0f, 0.0f, 0.0f, 0.0f};
        const int n_hor = std::min<int>(4, turn_branch.readout_w.rows);
        linear_vec(turn_branch.readout_w, st.branch_out.data(), turn_branch.readout_b.data(),
                   turn_logits.data(), st.qtmp, use_simd, false);

        SavaFrameOut out;
        out.frame_index   = st.frames;
        out.judged_frame  = st.frames - static_cast<int64_t>(cfg.lookahead_frames);
        out.speech_ontime = speech_ontime;
        out.speech        = speech_la;
        for (int k = 0; k < n_hor; ++k) {
            out.turn_horizons[static_cast<size_t>(k)] = sigmoid_f(turn_logits[static_cast<size_t>(k)]);
        }
        out.turn = out.turn_horizons[0];

        st.prev_speech = speech_ontime;
        st.frames     += 1;
        return out;
    }
};

// -----------------------------------------------------------------------------
// SavaTurnSegmenter (exact C++20 port of inworld/sava/segmenter.py)
// -----------------------------------------------------------------------------

SavaTurnSegmenter::SavaTurnSegmenter(SavaPolicy policy, int lookahead_frames)
    : policy_(policy), lag_(std::max(0, lookahead_frames)) {}

void SavaTurnSegmenter::reset() {
    has_open_     = false;
    start_frame_  = 0;
    last_judged_  = -1;
    speech_ms_    = 0;
    confident_ms_ = 0;
    pause_frames_ = 0;
}

SavaTurn SavaTurnSegmenter::close_turn(int64_t end_frame, const char * reason) {
    SavaTurn t;
    t.start_frame = start_frame_;
    t.end_frame   = end_frame;
    t.speech_ms   = speech_ms_;
    t.reason      = reason;
    t.kept        = (speech_ms_ >= policy_.min_speech_ms) ||
                    (confident_ms_ >= policy_.min_confident_speech_ms);
    has_open_     = false;
    return t;
}

bool SavaTurnSegmenter::feed(const SavaFrameOut & fr, SavaTurn & out_turn) {
    const int64_t judged = fr.frame_index - static_cast<int64_t>(lag_);
    if (judged < 0) return false;
    constexpr int kFrameMs = 40;
    last_judged_ = judged;

    const bool is_speech = fr.speech >= policy_.speech_threshold;
    if (!has_open_) {
        if (!is_speech) return false;
        const int64_t preroll = static_cast<int64_t>(std::llround(static_cast<double>(policy_.pre_roll_ms) / 40.0));
        start_frame_  = std::max<int64_t>(0, judged - preroll);
        has_open_     = true;
        speech_ms_    = 0;
        confident_ms_ = 0;
        pause_frames_ = 0;
    }
    if (is_speech) {
        pause_frames_ = 0;
        speech_ms_   += kFrameMs;
        if (fr.speech >= policy_.confident_speech_threshold) {
            confident_ms_ += kFrameMs;
        }
        return false;
    }
    pause_frames_ += 1;
    const int pause_ms = pause_frames_ * kFrameMs;
    if (pause_ms >= policy_.max_silence_ms) {
        out_turn = close_turn(fr.frame_index + 1, "silence");
        return true;
    }
    if (pause_ms >= policy_.min_silence_before_check_ms && fr.turn >= policy_.turn_threshold) {
        out_turn = close_turn(fr.frame_index + 1, "turn");
        return true;
    }
    return false;
}

bool SavaTurnSegmenter::finish(SavaTurn & out_turn) {
    if (!has_open_) return false;
    out_turn = close_turn(last_judged_ + 1, "end");
    return true;
}

// -----------------------------------------------------------------------------
// SavaModel Public Methods
// -----------------------------------------------------------------------------

SavaModel::SavaModel() : impl_(std::make_unique<Impl>()) {}
SavaModel::~SavaModel() = default;
SavaModel::SavaModel(SavaModel &&) noexcept = default;
SavaModel & SavaModel::operator=(SavaModel &&) noexcept = default;

bool SavaModel::load(const std::string & gguf_path, int n_threads) {
    unload();
    impl_->n_threads = std::max(1, n_threads);

    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = nullptr;
    gguf_context * ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx) {
        std::fprintf(stderr, "[SAVA] Failed to open GGUF: %s\n", gguf_path.c_str());
        return false;
    }

    auto read_attn_cfg = [&](const std::string & p) -> SavaAttnConfig {
        SavaAttnConfig a;
        a.num_heads      = static_cast<int>(get_u32_kv(ctx, (p + ".num_heads").c_str(), 8));
        a.num_kv_heads   = static_cast<int>(get_u32_kv(ctx, (p + ".num_kv_heads").c_str(), 2));
        a.head_dim       = static_cast<int>(get_u32_kv(ctx, (p + ".head_dim").c_str(), 64));
        a.sliding_window = static_cast<int>(get_u32_kv(ctx, (p + ".sliding_window").c_str(), 512));
        a.rope_theta     = get_f32_kv(ctx, (p + ".rope_theta").c_str(), 10000.0f);
        a.xsa            = get_u32_kv(ctx, (p + ".xsa").c_str(), 1) != 0;
        a.xsa_alpha      = get_f32_kv(ctx, (p + ".xsa_alpha").c_str(), 1.0f);
        return a;
    };

    const std::string arch = get_str_kv(ctx, "general.architecture", "");
    if (!arch.empty() && arch != "sava") {
        std::fprintf(stderr, "[SAVA] Unexpected GGUF architecture '%s' (expected 'sava')\n", arch.c_str());
        gguf_free(ctx);
        return false;
    }

    auto & c = impl_->cfg;
    impl_->quant_mode      = get_str_kv(ctx, "sava.quant_mode", "q8_0");
    c.sample_rate          = static_cast<int>(get_u32_kv(ctx, "sava.sample_rate", 16000));
    c.frame_samples        = static_cast<int>(get_u32_kv(ctx, "sava.frame_samples", 640));
    c.mel_bins             = static_cast<int>(get_u32_kv(ctx, "sava.mel_bins", 128));
    c.mel_fft              = static_cast<int>(get_u32_kv(ctx, "sava.mel_fft", 400));
    c.mel_hop              = static_cast<int>(get_u32_kv(ctx, "sava.mel_hop", 160));
    c.hidden_size          = static_cast<int>(get_u32_kv(ctx, "sava.hidden_size", 512));
    c.ffn_size             = static_cast<int>(get_u32_kv(ctx, "sava.ffn_size", 2048));
    c.rms_eps              = get_f32_kv(ctx, "sava.rms_eps", 1e-6f);
    c.vad_embed_size       = static_cast<int>(get_u32_kv(ctx, "sava.vad_embed_size", 64));
    c.lookahead_frames     = static_cast<int>(get_u32_kv(ctx, "sava.lookahead_frames", 3));
    c.mixer_context_frames = static_cast<int>(get_u32_kv(ctx, "sava.mixer_context_frames", 2));
    c.log_energy_floor     = get_f32_kv(ctx, "sava.log_energy_floor", 1e-5f);

    c.layers = split_csv(get_str_kv(ctx, "sava.layers", "mamba,mamba,mamba,attention"));
    c.turn_horizons.clear();
    for (const auto & hs : split_csv(get_str_kv(ctx, "sava.turn_horizons", "0,5,10,20"))) {
        c.turn_horizons.push_back(std::atoi(hs.c_str()));
    }
    if (c.turn_horizons.empty()) c.turn_horizons = {0, 5, 10, 20};

    c.mamba.expand      = static_cast<int>(get_u32_kv(ctx, "sava.mamba.expand", 2));
    c.mamba.head_dim    = static_cast<int>(get_u32_kv(ctx, "sava.mamba.head_dim", 64));
    c.mamba.state_size  = static_cast<int>(get_u32_kv(ctx, "sava.mamba.state_size", 128));
    c.mamba.num_groups  = static_cast<int>(get_u32_kv(ctx, "sava.mamba.num_groups", 1));
    c.mamba.conv_kernel = static_cast<int>(get_u32_kv(ctx, "sava.mamba.conv_kernel", 4));

    c.trunk_attn       = read_attn_cfg("sava.attn");
    c.vad_hidden_size  = static_cast<int>(get_u32_kv(ctx, "sava.vad.hidden_size", 512));
    c.vad_ffn_size     = static_cast<int>(get_u32_kv(ctx, "sava.vad.ffn_size", 1536));
    c.vad_attn         = read_attn_cfg("sava.vad.attn");
    c.turn_hidden_size = static_cast<int>(get_u32_kv(ctx, "sava.turn.hidden_size", 512));
    c.turn_ffn_size    = static_cast<int>(get_u32_kv(ctx, "sava.turn.ffn_size", 1536));
    c.turn_attn        = read_attn_cfg("sava.turn.attn");

    FILE * fp = std::fopen(gguf_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[SAVA] Failed to open file for tensor load: %s\n", gguf_path.c_str());
        gguf_free(ctx);
        return false;
    }

    const size_t data_off = gguf_get_data_offset(ctx);
    bool ok = true;

    const int mix_in_dim = c.mixer_context_frames * impl_->row_width();
    ok = ok && read_weight_mat(fp, ctx, data_off, "mixer.projection.weight", c.hidden_size, mix_in_dim, impl_->mixer_proj);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "mixer.norm.weight", impl_->mixer_norm);

    impl_->trunk.resize(c.layers.size());
    for (size_t i = 0; i < c.layers.size() && ok; ++i) {
        const std::string p = "trunk." + std::to_string(i);
        if (c.layers[i] == "mamba") {
            impl_->trunk[i].is_mamba = true;
            ok = load_mamba_block(fp, ctx, data_off, p, c.hidden_size, c.ffn_size, c.mamba, impl_->trunk[i].mamba);
        } else {
            impl_->trunk[i].is_mamba = false;
            ok = load_attn_block(fp, ctx, data_off, p, c.hidden_size, c.ffn_size, c.trunk_attn, impl_->trunk[i].attn);
        }
    }

    ok = ok && read_tensor_f32(fp, ctx, data_off, "final_norm.weight", impl_->final_norm);

    // VAD branch
    ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_norm.weight", impl_->vad_norm);
    ok = ok && read_weight_mat(fp, ctx, data_off, "vad_branch.down.weight", c.vad_hidden_size, c.hidden_size, impl_->vad_branch.down);
    ok = ok && load_attn_block(fp, ctx, data_off, "vad_branch.block", c.vad_hidden_size, c.vad_ffn_size, c.vad_attn, impl_->vad_branch.block);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_branch.out_norm.weight", impl_->vad_branch.out_norm);
    ok = ok && read_weight_mat(fp, ctx, data_off, "vad_branch.readout.weight", 1, c.vad_hidden_size, impl_->vad_branch.readout_w);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_branch.readout.bias", impl_->vad_branch.readout_b);
    if (c.lookahead_frames > 0) {
        ok = ok && read_weight_mat(fp, ctx, data_off, "vad_la_readout.weight", 1, c.vad_hidden_size, impl_->vad_la_w);
        ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_la_readout.bias", impl_->vad_la_b);
    }

    // Turn branch
    const int n_hor = static_cast<int>(c.turn_horizons.size());
    ok = ok && read_tensor_f32(fp, ctx, data_off, "turn_norm.weight", impl_->turn_norm);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_embed.weight", impl_->vad_embed_w);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "vad_embed.bias", impl_->vad_embed_b);
    ok = ok && read_weight_mat(fp, ctx, data_off, "turn_branch.down.weight", c.turn_hidden_size, c.hidden_size + c.vad_embed_size, impl_->turn_branch.down);
    ok = ok && load_attn_block(fp, ctx, data_off, "turn_branch.block", c.turn_hidden_size, c.turn_ffn_size, c.turn_attn, impl_->turn_branch.block);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "turn_branch.out_norm.weight", impl_->turn_branch.out_norm);
    ok = ok && read_weight_mat(fp, ctx, data_off, "turn_branch.readout.weight", n_hor, c.turn_hidden_size, impl_->turn_branch.readout_w);
    ok = ok && read_tensor_f32(fp, ctx, data_off, "turn_branch.readout.bias", impl_->turn_branch.readout_b);

    std::fclose(fp);
    gguf_free(ctx);

    if (!ok) {
        unload();
        return false;
    }

    impl_->mel.init(c.mel_fft, c.mel_bins, c.sample_rate);

    size_t bytes = impl_->mixer_proj.byte_size()
                 + impl_->mixer_norm.size() * sizeof(float)
                 + impl_->final_norm.size() * sizeof(float)
                 + impl_->vad_norm.size() * sizeof(float)
                 + impl_->vad_branch.byte_size()
                 + impl_->vad_la_w.byte_size() + impl_->vad_la_b.size() * sizeof(float)
                 + impl_->turn_norm.size() * sizeof(float)
                 + (impl_->vad_embed_w.size() + impl_->vad_embed_b.size()) * sizeof(float)
                 + impl_->turn_branch.byte_size();
    for (const auto & b : impl_->trunk) bytes += b.byte_size();
    impl_->total_bytes = bytes;
    impl_->loaded      = true;
    return true;
}

void SavaModel::unload() {
    impl_ = std::make_unique<Impl>();
}

bool SavaModel::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const SavaConfig & SavaModel::config() const noexcept { return impl_->cfg; }
size_t SavaModel::weight_bytes() const noexcept { return impl_ ? impl_->total_bytes : 0; }

std::string SavaModel::backend_name() const {
    if (!sava_simd_enabled()) return "CPU-Scalar";
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return "CPU-AVX512-VNNI";
#elif defined(__AVX2__) && defined(__FMA__)
    return "CPU-AVX2";
#elif defined(__ARM_NEON)
    return "CPU-NEON";
#else
    return "CPU-Scalar";
#endif
}

SavaState SavaModel::create_state() const {
    SavaState st;
    reset_state(st);
    return st;
}

void SavaModel::reset_state(SavaState & st) const {
    if (!st.impl) st.impl = std::make_unique<SavaState::Impl>();
    auto & s = *st.impl;
    const auto & c = impl_->cfg;
    const int ctx_len  = c.mel_fft - c.mel_hop;
    const int rw       = impl_->row_width();
    const int inner    = c.mamba.expand * c.hidden_size;
    const int n_heads  = inner / c.mamba.head_dim;
    const int bc_w     = c.mamba.num_groups * c.mamba.state_size;
    const int conv_dim = inner + 2 * bc_w;

    s.mel_ctx.assign(static_cast<size_t>(ctx_len), 0.0f);
    s.mixer_tail.assign(static_cast<size_t>(std::max(0, c.mixer_context_frames - 1) * rw), 0.0f);
    s.mamba_states.clear();
    s.attn_states.clear();

    auto init_attn_state = [](const SavaAttnConfig & ac) -> AttnStreamState {
        AttnStreamState a;
        const size_t sz = static_cast<size_t>(ac.num_kv_heads) * static_cast<size_t>(ac.sliding_window) * static_cast<size_t>(ac.head_dim);
        a.k_cache.assign(sz, 0.0f);
        a.v_cache.assign(sz, 0.0f);
        a.offset = 0;
        return a;
    };

    for (const auto & blk : impl_->trunk) {
        if (blk.is_mamba) {
            MambaStreamState ms;
            ms.conv_tail.assign(static_cast<size_t>(std::max(0, c.mamba.conv_kernel - 1) * conv_dim), 0.0f);
            ms.ssm.assign(static_cast<size_t>(n_heads * c.mamba.head_dim * c.mamba.state_size), 0.0f);
            s.mamba_states.push_back(std::move(ms));
        } else {
            s.attn_states.push_back(init_attn_state(c.trunk_attn));
        }
    }
    s.vad_attn  = init_attn_state(c.vad_attn);
    s.turn_attn = init_attn_state(c.turn_attn);

    s.prev_speech = 0.0f;
    s.frames      = 0;
    s.closed      = false;
    s.pending.clear();

    const int max_ffn = std::max({c.ffn_size, c.vad_ffn_size, c.turn_ffn_size});
    const int max_win = std::max({c.trunk_attn.sliding_window, c.vad_attn.sliding_window, c.turn_attn.sliding_window});
    const int max_qkv = std::max({
        c.trunk_attn.num_heads * c.trunk_attn.head_dim + 2 * c.trunk_attn.num_kv_heads * c.trunk_attn.head_dim,
        c.vad_attn.num_heads   * c.vad_attn.head_dim   + 2 * c.vad_attn.num_kv_heads   * c.vad_attn.head_dim,
        c.turn_attn.num_heads  * c.turn_attn.head_dim  + 2 * c.turn_attn.num_kv_heads  * c.turn_attn.head_dim,
    });
    const int max_h = std::max({c.hidden_size, c.vad_hidden_size, c.turn_hidden_size});

    s.pcm_win.assign(static_cast<size_t>(ctx_len + c.frame_samples), 0.0f);
    s.pow_spec.assign(static_cast<size_t>(c.mel_fft / 2 + 1), 0.0f);
    s.cur_row.assign(static_cast<size_t>(rw), 0.0f);
    s.mix_in.assign(static_cast<size_t>(c.mixer_context_frames * rw), 0.0f);
    s.h.assign(static_cast<size_t>(max_h), 0.0f);
    s.h_norm.assign(static_cast<size_t>(max_h), 0.0f);
    s.m_proj.assign(static_cast<size_t>(inner + conv_dim + n_heads), 0.0f);
    s.m_xbc.assign(static_cast<size_t>(conv_dim), 0.0f);
    s.m_y.assign(static_cast<size_t>(inner), 0.0f);
    s.mlp_up.assign(static_cast<size_t>(2 * max_ffn), 0.0f);
    s.mlp_act.assign(static_cast<size_t>(max_ffn), 0.0f);
    s.qkv.assign(static_cast<size_t>(max_qkv), 0.0f);
    s.attn_scores.assign(static_cast<size_t>(max_win), 0.0f);
    s.attn_out.assign(static_cast<size_t>(max_h), 0.0f);
    s.branch_in.assign(static_cast<size_t>(c.hidden_size + c.vad_embed_size), 0.0f);
    s.branch_h.assign(static_cast<size_t>(max_h), 0.0f);
    s.branch_out.assign(static_cast<size_t>(max_h), 0.0f);
}

SavaFrameOut SavaModel::step_frame(const float * pcm_640, SavaState & st) const {
    if (!is_loaded() || !st.impl) return SavaFrameOut{};
    return impl_->step_frame_impl(pcm_640, *st.impl);
}

std::vector<SavaFrameOut> SavaModel::push_samples(const float * pcm, size_t n_samples, SavaState & st) const {
    std::vector<SavaFrameOut> outs;
    if (!is_loaded() || !st.impl || st.impl->closed || n_samples == 0) return outs;
    auto & s = *st.impl;
    const size_t fs = static_cast<size_t>(impl_->cfg.frame_samples);

    // Fast path: empty pending buffer, step whole frames straight from input pointer
    size_t offset = 0;
    if (s.pending.empty()) {
        const size_t whole_frames = n_samples / fs;
        outs.reserve(whole_frames);
        for (size_t f = 0; f < whole_frames; ++f) {
            outs.push_back(impl_->step_frame_impl(pcm + f * fs, s));
        }
        offset = whole_frames * fs;
        if (offset < n_samples) {
            s.pending.insert(s.pending.end(), pcm + offset, pcm + n_samples);
        }
        return outs;
    }

    s.pending.insert(s.pending.end(), pcm, pcm + n_samples);
    const size_t whole_frames = s.pending.size() / fs;
    outs.reserve(whole_frames);
    for (size_t f = 0; f < whole_frames; ++f) {
        outs.push_back(impl_->step_frame_impl(s.pending.data() + f * fs, s));
    }
    const size_t consumed = whole_frames * fs;
    if (consumed > 0) {
        s.pending.erase(s.pending.begin(), s.pending.begin() + static_cast<std::ptrdiff_t>(consumed));
    }
    return outs;
}

std::vector<SavaFrameOut> SavaModel::flush(SavaState & st) const {
    std::vector<SavaFrameOut> outs;
    if (!is_loaded() || !st.impl || st.impl->closed) return outs;
    auto & s = *st.impl;
    const size_t fs  = static_cast<size_t>(impl_->cfg.frame_samples);
    const int    lag = impl_->cfg.lookahead_frames;

    if (!s.pending.empty()) {
        const size_t pad = (fs - (s.pending.size() % fs)) % fs;
        if (pad > 0) s.pending.insert(s.pending.end(), pad, 0.0f);
        const size_t n_frames = s.pending.size() / fs;
        for (size_t f = 0; f < n_frames; ++f) {
            outs.push_back(impl_->step_frame_impl(s.pending.data() + f * fs, s));
        }
        s.pending.clear();
    }
    if (lag > 0) {
        std::vector<float> zeros(fs, 0.0f);
        for (int i = 0; i < lag; ++i) {
            outs.push_back(impl_->step_frame_impl(zeros.data(), s));
        }
    }
    s.closed = true;
    return outs;
}

SavaClipResult SavaModel::analyze(const float * pcm, size_t n_samples, const SavaPolicy & policy) const {
    SavaClipResult res;
    if (!is_loaded() || n_samples == 0) return res;

    const auto t0 = std::chrono::steady_clock::now();
    SavaState st = create_state();
    const size_t fs  = static_cast<size_t>(impl_->cfg.frame_samples);
    const int    lag = impl_->cfg.lookahead_frames;
    const size_t n_audio_frames = (n_samples + fs - 1) / fs;

    auto pushed  = push_samples(pcm, n_samples, st);
    auto flushed = flush(st);

    std::vector<SavaFrameOut> all;
    all.reserve(pushed.size() + flushed.size());
    all.insert(all.end(), pushed.begin(), pushed.end());
    all.insert(all.end(), flushed.begin(), flushed.end());

    // Segment turns exactly as a live stream would
    SavaTurnSegmenter seg(policy, lag);
    for (const auto & fr : all) {
        SavaTurn closed;
        if (seg.feed(fr, closed)) res.turns.push_back(std::move(closed));
    }
    {
        SavaTurn tail;
        if (seg.finish(tail)) res.turns.push_back(std::move(tail));
    }

    // Frame-aligned curves of length n_audio_frames
    res.speech.assign(n_audio_frames, 0.0f);
    res.speech_ontime.assign(n_audio_frames, 0.0f);
    res.turn.assign(n_audio_frames, 0.0f);
    res.turn_horizons.assign(n_audio_frames, {0.0f, 0.0f, 0.0f, 0.0f});

    for (size_t i = 0; i < all.size(); ++i) {
        if (i < n_audio_frames) {
            res.speech_ontime[i] = all[i].speech_ontime;
            res.turn[i]          = all[i].turn;
            res.turn_horizons[i] = all[i].turn_horizons;
        }
        const int64_t j = all[i].judged_frame;
        if (j >= 0 && static_cast<size_t>(j) < n_audio_frames) {
            res.speech[static_cast<size_t>(j)] = all[i].speech;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.audio_sec = static_cast<double>(n_samples) / static_cast<double>(impl_->cfg.sample_rate);
    res.total_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.rtf       = (res.total_ms > 0.0) ? (res.audio_sec / (res.total_ms * 1e-3)) : 0.0;
    return res;
}

} // namespace llama_voice
