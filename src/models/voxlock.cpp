#include "llama_voice/voxlock.hpp"

#include "llama_voice/vad.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int   kNBand = 32;
constexpr int   kNFft  = 512;
constexpr int   kHop   = 128;
constexpr int   kNFreq = 257;

constexpr std::array<int, kNBand> kBandWidths = {
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    16, 16, 16, 16, 16,
    64, 8
};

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

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Fast radix-2 512-point FFT tables (shared across STFT, iSTFT, and Kaldi fbank).
struct Fft512 {
    std::vector<std::pair<int, int>> swaps;
    std::vector<float>               tw_re;
    std::vector<float>               tw_im;

    Fft512() {
        constexpr int n = 512;
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) swaps.emplace_back(i, j);
        }
        tw_re.assign(n - 1, 0.0f);
        tw_im.assign(n - 1, 0.0f);
        for (int len = 2; len <= n; len <<= 1) {
            const double ang = -2.0 * 3.14159265358979323846 / static_cast<double>(len);
            const double wre = std::cos(ang);
            const double wim = std::sin(ang);
            double cur_re = 1.0, cur_im = 0.0;
            const int off = len / 2 - 1;
            for (int k = 0; k < len / 2; ++k) {
                tw_re[static_cast<size_t>(off + k)] = static_cast<float>(cur_re);
                tw_im[static_cast<size_t>(off + k)] = static_cast<float>(cur_im);
                const double nre = cur_re * wre - cur_im * wim;
                const double nim = cur_re * wim + cur_im * wre;
                cur_re = nre;
                cur_im = nim;
            }
        }
    }

    void forward(float * re, float * im) const noexcept {
        for (const auto & s : swaps) {
            std::swap(re[s.first], re[s.second]);
            std::swap(im[s.first], im[s.second]);
        }
        for (int len = 2; len <= 512; len <<= 1) {
            const int half = len >> 1;
            const float * tr = tw_re.data() + (half - 1);
            const float * ti = tw_im.data() + (half - 1);
            for (int i = 0; i < 512; i += len) {
                for (int k = 0; k < half; ++k) {
                    const float cr = tr[k];
                    const float ci = ti[k];
                    const float ur = re[i + k];
                    const float ui = im[i + k];
                    const float vr = re[i + k + half] * cr - im[i + k + half] * ci;
                    const float vi = re[i + k + half] * ci + im[i + k + half] * cr;
                    re[i + k]        = ur + vr;
                    im[i + k]        = ui + vi;
                    re[i + k + half] = ur - vr;
                    im[i + k + half] = ui - vi;
                }
            }
        }
    }

    // Real inverse FFT from [0..256] complex bins into 512 real samples (matching torch.fft.irfft).
    void inverse_real(const float * in_re, const float * in_im, float * out_512) const noexcept {
        float re[512];
        float im[512];
        re[0]   = in_re[0];
        im[0]   = 0.0f;
        re[256] = in_re[256];
        im[256] = 0.0f;
        for (int k = 1; k < 256; ++k) {
            // IFFT(X) = conj(FFT(conj(X))) / N
            re[k]       =  in_re[k];
            im[k]       = -in_im[k];
            re[512 - k] =  in_re[k];
            im[512 - k] =  in_im[k];
        }
        forward(re, im);
        constexpr float inv_n = 1.0f / 512.0f;
        for (int i = 0; i < 512; ++i) {
            out_512[i] = re[i] * inv_n;
        }
    }
};

inline bool env_flag_on(const char * name, bool def_val) noexcept {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return v[0] != '0';
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define LV_VOXLOCK_HAVE_AVX512_VNNI 1
#define LV_VOXLOCK_AVX512_ATTR
#define LV_VOXLOCK_AVX512_INLINE_ATTR __attribute__((always_inline))
inline bool voxlock_has_avx512_vnni() noexcept { return true; }
#else
#define LV_VOXLOCK_HAVE_AVX512_VNNI 1
#define LV_VOXLOCK_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"), noinline))
#define LV_VOXLOCK_AVX512_INLINE_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"), always_inline))
inline bool voxlock_has_avx512_vnni() noexcept {
    static const bool avail = []() noexcept -> bool {
        if (!env_flag_on("GGML_ARIFI_VOXLOCK_RT_AVX512", true)) return false;
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vnni");
    }();
    return avail;
}
#endif
#else
#define LV_VOXLOCK_HAVE_AVX512_VNNI 0
inline bool voxlock_has_avx512_vnni() noexcept { return false; }
#endif

// Compact matrix holding either F32 or quantized Q8_0 rows for fast SIMD matvec/matmul.
struct WeightMat {
    int rows     = 0;
    int rows_pad = 0; // padded to multiple of 16 for Pack16 kernels
    int cols     = 0;
    bool is_q8   = false;
    bool is_p16  = false;

    std::vector<float>   f32;          // [rows * cols] when !is_q8
    std::vector<float>   q8_scales;    // [rows * (cols / 32)] (legacy OPT=0)
    std::vector<float>   q8_p16_scales;// [(rows_pad/16) * (cols/32) * 16] (OPT=1 Pack16)
    std::vector<uint8_t> q8_p16;       // [(rows_pad/16) * (cols/32) * 8 * 64] (OPT=1 Pack16 u8 = q8^0x80)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    std::vector<uint8_t> q8_u8;        // [rows * cols] = q8_qs + 128 (legacy OPT=0)
#else
    std::vector<int8_t>  q8_qs;        // [rows * cols] (legacy OPT=0)
#endif

    size_t mem_bytes() const noexcept {
        if (is_q8) {
            if (is_p16) {
                return q8_p16_scales.size() * sizeof(float) + q8_p16.size();
            }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            return q8_scales.size() * sizeof(float) + q8_u8.size();
#else
            return q8_scales.size() * sizeof(float) + q8_qs.size();
#endif
        }
        return f32.size() * sizeof(float);
    }
};

struct QuantVecQ8 {
    static constexpr int kMaxCols   = 1024;
    static constexpr int kMaxBlocks = kMaxCols / 32;
    int                  n_blocks = 0;
    alignas(64) float    scales[kMaxBlocks]{};
    alignas(64) int8_t   qs[kMaxCols]{};
    alignas(64) int32_t  blk_sums[kMaxBlocks]{};
};

#if LV_VOXLOCK_HAVE_AVX512_VNNI
LV_VOXLOCK_AVX512_ATTR
static void quantize_vec_q8_avx512(const float * x, int cols, QuantVecQ8 & q) noexcept {
    const int nb = cols >> 5;
    q.n_blocks = nb;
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
}
#endif

inline void quantize_vec_q8(const float * x, int cols, QuantVecQ8 & q, bool use_simd = true) noexcept {
#if LV_VOXLOCK_HAVE_AVX512_VNNI
    if (use_simd && voxlock_has_avx512_vnni()) {
        quantize_vec_q8_avx512(x, cols, q);
        return;
    }
#else
    (void) use_simd;
#endif
    const int nb = cols >> 5;
    q.n_blocks = nb;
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

inline float dot_f32_simd(const float * a, const float * b, int n, bool use_simd) noexcept {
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
#elif defined(__AVX2__)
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
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#elif defined(__ARM_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
        }
        float sum = vaddvq_f32(acc);
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#endif
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float dot_q8_row(const WeightMat & w, int row, const QuantVecQ8 & qx, bool use_simd) noexcept {
    const int nb = qx.n_blocks;
    const float * ws = w.q8_scales.data() + static_cast<size_t>(row) * static_cast<size_t>(nb);
    const float * xs = qx.scales;
    const int8_t * xq = qx.qs;

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const uint8_t * wu = w.q8_u8.data() + static_cast<size_t>(row) * static_cast<size_t>(w.cols);
    const int32_t * xbs = qx.blk_sums;
    if (use_simd) {
        float total = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wu + (b << 5)));
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b << 5)));
            const __m256i p  = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vw, vx);
            const __m128i lo = _mm256_castsi256_si128(p);
            const __m128i hi = _mm256_extracti128_si256(p, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            const int32_t dot_i = _mm_cvtsi128_si32(s) - (xbs[b] << 7);
            total += static_cast<float>(dot_i) * (ws[b] * xs[b]);
        }
        return total;
    }
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t acc = 0;
        const int off = b << 5;
        for (int i = 0; i < 32; ++i) acc += (static_cast<int32_t>(wu[off + i]) - 128) * static_cast<int32_t>(xq[off + i]);
        total += static_cast<float>(acc) * (ws[b] * xs[b]);
    }
    return total;
#else
    const int8_t * wq = w.q8_qs.data() + static_cast<size_t>(row) * static_cast<size_t>(w.cols);
    if (use_simd) {
#if defined(__AVX2__)
        const __m256i ones16 = _mm256_set1_epi16(1);
        float total = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wq + (b << 5)));
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (b << 5)));
            const __m256i ax = _mm256_abs_epi8(vx);
            const __m256i sw = _mm256_sign_epi8(vw, vx);
            const __m256i p16 = _mm256_maddubs_epi16(ax, sw);
            const __m256i p32 = _mm256_madd_epi16(p16, ones16);
            const __m128i lo = _mm256_castsi256_si128(p32);
            const __m128i hi = _mm256_extracti128_si256(p32, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            total += static_cast<float>(_mm_cvtsi128_si32(s)) * (ws[b] * xs[b]);
        }
        return total;
#endif
    }
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t acc = 0;
        const int off = b << 5;
        for (int i = 0; i < 32; ++i) acc += static_cast<int32_t>(wq[off + i]) * static_cast<int32_t>(xq[off + i]);
        total += static_cast<float>(acc) * (ws[b] * xs[b]);
    }
    return total;
#endif
}

// Legacy 4-row-tiled Q8_0 matvec (used when GGML_ARIFI_VOXLOCK_OPT=0 for ABBA comparison).
inline void matvec_q8_range(const WeightMat & w, int r0, int nrows, const QuantVecQ8 & qx,
                            const float * bias, float * y, bool use_simd, bool add) noexcept {
    const int nb = qx.n_blocks;
    const float * xs = qx.scales;
    const int8_t * xq = qx.qs;
    int r = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    if (use_simd) {
        const int32_t * xbs = qx.blk_sums;
        const size_t stride_w = static_cast<size_t>(w.cols);
        const size_t stride_s = static_cast<size_t>(nb);
        for (; r + 4 <= nrows; r += 4) {
            const size_t row_base = static_cast<size_t>(r0 + r);
            const uint8_t * w0 = w.q8_u8.data() + (row_base + 0) * stride_w;
            const uint8_t * w1 = w.q8_u8.data() + (row_base + 1) * stride_w;
            const uint8_t * w2 = w.q8_u8.data() + (row_base + 2) * stride_w;
            const uint8_t * w3 = w.q8_u8.data() + (row_base + 3) * stride_w;
            const float * s0 = w.q8_scales.data() + (row_base + 0) * stride_s;
            const float * s1 = w.q8_scales.data() + (row_base + 1) * stride_s;
            const float * s2 = w.q8_scales.data() + (row_base + 2) * stride_s;
            const float * s3 = w.q8_scales.data() + (row_base + 3) * stride_s;
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int off = b << 5;
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + off));
                const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0 + off)), vx);
                const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1 + off)), vx);
                const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w2 + off)), vx);
                const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w3 + off)), vx);
                const __m256i h01 = _mm256_hadd_epi32(p0, p1);
                const __m256i h23 = _mm256_hadd_epi32(p2, p3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
                const __m128i corr = _mm_sub_epi32(sum4, _mm_set1_epi32(xbs[b] << 7));
                const __m128  ws4  = _mm_set_ps(s3[b], s2[b], s1[b], s0[b]);
                const __m128  sc4  = _mm_mul_ps(ws4, _mm_set1_ps(xs[b]));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(corr), sc4, acc);
            }
            if (bias) acc = _mm_add_ps(acc, _mm_loadu_ps(bias + r));
            if (add)  acc = _mm_add_ps(acc, _mm_loadu_ps(y + r));
            _mm_storeu_ps(y + r, acc);
        }
    }
#elif defined(__AVX2__)
    if (use_simd) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t stride_w = static_cast<size_t>(w.cols);
        const size_t stride_s = static_cast<size_t>(nb);
        for (; r + 4 <= nrows; r += 4) {
            const size_t row_base = static_cast<size_t>(r0 + r);
            const int8_t * w0 = w.q8_qs.data() + (row_base + 0) * stride_w;
            const int8_t * w1 = w.q8_qs.data() + (row_base + 1) * stride_w;
            const int8_t * w2 = w.q8_qs.data() + (row_base + 2) * stride_w;
            const int8_t * w3 = w.q8_qs.data() + (row_base + 3) * stride_w;
            const float * s0 = w.q8_scales.data() + (row_base + 0) * stride_s;
            const float * s1 = w.q8_scales.data() + (row_base + 1) * stride_s;
            const float * s2 = w.q8_scales.data() + (row_base + 2) * stride_s;
            const float * s3 = w.q8_scales.data() + (row_base + 3) * stride_s;
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const int off = b << 5;
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + off));
                const __m256i ax = _mm256_abs_epi8(vx);
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0 + off)), vx)), ones16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1 + off)), vx)), ones16);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w2 + off)), vx)), ones16);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w3 + off)), vx)), ones16);
                const __m256i h01 = _mm256_hadd_epi32(p0, p1);
                const __m256i h23 = _mm256_hadd_epi32(p2, p3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
                const __m128  ws4  = _mm_set_ps(s3[b], s2[b], s1[b], s0[b]);
                const __m128  sc4  = _mm_mul_ps(ws4, _mm_set1_ps(xs[b]));
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), sc4, acc);
            }
            if (bias) acc = _mm_add_ps(acc, _mm_loadu_ps(bias + r));
            if (add)  acc = _mm_add_ps(acc, _mm_loadu_ps(y + r));
            _mm_storeu_ps(y + r, acc);
        }
    }
#endif
    for (; r < nrows; ++r) {
        const float v = dot_q8_row(w, r0 + r, qx, use_simd) + (bias ? bias[r] : 0.0f);
        y[r] = add ? (y[r] + v) : v;
    }
}

// -----------------------------------------------------------------------------
// Pack16 Zero-Horizontal-Sum Batched Q8_0 GEMM (M=1..8 vectors per weight read)
// -----------------------------------------------------------------------------

#if LV_VOXLOCK_HAVE_AVX512_VNNI
template <int M>
LV_VOXLOCK_AVX512_ATTR
static void matmat_q8_p16_avx512_m(const WeightMat & w, int r0, int nrows,
                                   const QuantVecQ8 * qx,
                                   const float * bias, float * const * ys, bool add) noexcept {
    const int nb = w.cols >> 5;
    const int rt0 = r0 >> 4;
    const int n_tiles = (nrows + 15) >> 4;
    const size_t tile_w_stride = static_cast<size_t>(nb) * 512u;
    const size_t tile_s_stride = static_cast<size_t>(nb) * 16u;
    const uint8_t * base_w = w.q8_p16.data() + static_cast<size_t>(rt0) * tile_w_stride;
    const float *   base_s = w.q8_p16_scales.data() + static_cast<size_t>(rt0) * tile_s_stride;

    int rt = 0;
    if constexpr (M == 1) {
        // Dual-tile 32x1 unroll for M=1: doubles VNNI ILP with zero horizontal sums
        for (; rt + 2 <= n_tiles; rt += 2) {
            const int row_off0 = rt << 4;
            const int row_off1 = (rt + 1) << 4;
            if (row_off1 + 16 > nrows) break;
            const uint8_t * wp0 = base_w + static_cast<size_t>(rt) * tile_w_stride;
            const uint8_t * wp1 = wp0 + tile_w_stride;
            const float *   sp0 = base_s + static_cast<size_t>(rt) * tile_s_stride;
            const float *   sp1 = sp0 + tile_s_stride;
            __m512 y0 = bias ? _mm512_loadu_ps(bias + row_off0) : _mm512_setzero_ps();
            __m512 y1 = bias ? _mm512_loadu_ps(bias + row_off1) : _mm512_setzero_ps();
            if (add) {
                y0 = _mm512_add_ps(y0, _mm512_loadu_ps(ys[0] + row_off0));
                y1 = _mm512_add_ps(y1, _mm512_loadu_ps(ys[0] + row_off1));
            }
            for (int b = 0; b < nb; ++b) {
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                const int32_t * x32 = reinterpret_cast<const int32_t *>(qx[0].qs + (b << 5));
                for (int g = 0; g < 8; ++g) {
                    const __m512i vx = _mm512_set1_epi32(x32[g]);
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp0)), vx);
                    a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp1)), vx);
                    wp0 += 64;
                    wp1 += 64;
                }
                const __m512i corr = _mm512_set1_epi32(qx[0].blk_sums[b] << 7);
                const __m512  vxs  = _mm512_set1_ps(qx[0].scales[b]);
                y0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, corr)), _mm512_mul_ps(_mm512_loadu_ps(sp0), vxs), y0);
                y1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, corr)), _mm512_mul_ps(_mm512_loadu_ps(sp1), vxs), y1);
                sp0 += 16;
                sp1 += 16;
            }
            _mm512_storeu_ps(ys[0] + row_off0, y0);
            _mm512_storeu_ps(ys[0] + row_off1, y1);
        }
    }

    for (; rt < n_tiles; ++rt) {
        const int row_off = rt << 4;
        const int rem = nrows - row_off;
        const __mmask16 mask = (rem >= 16) ? static_cast<__mmask16>(0xFFFFu)
                                           : static_cast<__mmask16>((1u << rem) - 1u);
        const uint8_t * wp = base_w + static_cast<size_t>(rt) * tile_w_stride;
        const float *   sp = base_s + static_cast<size_t>(rt) * tile_s_stride;
        const __m512 vb = bias ? ((rem >= 16) ? _mm512_loadu_ps(bias + row_off)
                                              : _mm512_maskz_loadu_ps(mask, bias + row_off))
                               : _mm512_setzero_ps();
        __m512 y[M];
        for (int m = 0; m < M; ++m) {
            if (add) {
                const __m512 prev = (rem >= 16) ? _mm512_loadu_ps(ys[m] + row_off)
                                                : _mm512_maskz_loadu_ps(mask, ys[m] + row_off);
                y[m] = _mm512_add_ps(prev, vb);
            } else {
                y[m] = vb;
            }
        }
        for (int b = 0; b < nb; ++b) {
            __m512i a[M];
            const int32_t * x32[M];
            for (int m = 0; m < M; ++m) {
                a[m]   = _mm512_setzero_si512();
                x32[m] = reinterpret_cast<const int32_t *>(qx[m].qs + (b << 5));
            }
            for (int g = 0; g < 8; ++g) {
                const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp));
                wp += 64;
                for (int m = 0; m < M; ++m) {
                    a[m] = _mm512_dpbusd_epi32(a[m], vw, _mm512_set1_epi32(x32[m][g]));
                }
            }
            const __m512 ws = _mm512_loadu_ps(sp);
            sp += 16;
            for (int m = 0; m < M; ++m) {
                const __m512i c = _mm512_sub_epi32(a[m], _mm512_set1_epi32(qx[m].blk_sums[b] << 7));
                const __m512 sc = _mm512_mul_ps(ws, _mm512_set1_ps(qx[m].scales[b]));
                y[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c), sc, y[m]);
            }
        }
        if (rem >= 16) {
            for (int m = 0; m < M; ++m) _mm512_storeu_ps(ys[m] + row_off, y[m]);
        } else {
            for (int m = 0; m < M; ++m) _mm512_mask_storeu_ps(ys[m] + row_off, mask, y[m]);
        }
    }
}

static void matmat_q8_p16_avx512(const WeightMat & w, int r0, int nrows, int M,
                                 const QuantVecQ8 * qx,
                                 const float * bias, float * const * ys, bool add) noexcept {
    switch (M) {
        case 8: matmat_q8_p16_avx512_m<8>(w, r0, nrows, qx, bias, ys, add); return;
        case 4: matmat_q8_p16_avx512_m<4>(w, r0, nrows, qx, bias, ys, add); return;
        case 3: matmat_q8_p16_avx512_m<3>(w, r0, nrows, qx, bias, ys, add); return;
        case 2: matmat_q8_p16_avx512_m<2>(w, r0, nrows, qx, bias, ys, add); return;
        case 1: matmat_q8_p16_avx512_m<1>(w, r0, nrows, qx, bias, ys, add); return;
        case 5: matmat_q8_p16_avx512_m<5>(w, r0, nrows, qx, bias, ys, add); return;
        case 6: matmat_q8_p16_avx512_m<6>(w, r0, nrows, qx, bias, ys, add); return;
        case 7: matmat_q8_p16_avx512_m<7>(w, r0, nrows, qx, bias, ys, add); return;
        default: break;
    }
    int off = 0;
    while (off < M) {
        const int take = std::min(8, M - off);
        matmat_q8_p16_avx512(w, r0, nrows, take, qx + off, bias, ys + off, add);
        off += take;
    }
}
#endif

#if defined(__AVX2__)
template <int M>
static void matmat_q8_p16_avx2_m(const WeightMat & w, int r0, int nrows,
                                 const QuantVecQ8 * qx,
                                 const float * bias, float * const * ys, bool add) noexcept {
    const int nb = w.cols >> 5;
    const int rt0 = r0 >> 4;
    const int n_tiles = (nrows + 15) >> 4;
    const size_t tile_w_stride = static_cast<size_t>(nb) * 512u;
    const size_t tile_s_stride = static_cast<size_t>(nb) * 16u;
    const uint8_t * base_w = w.q8_p16.data() + static_cast<size_t>(rt0) * tile_w_stride;
    const float *   base_s = w.q8_p16_scales.data() + static_cast<size_t>(rt0) * tile_s_stride;
    const __m256i sign80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int rt = 0; rt < n_tiles; ++rt) {
        const int row_off = rt << 4;
        const int rem = nrows - row_off;
        const uint8_t * wp = base_w + static_cast<size_t>(rt) * tile_w_stride;
        const float *   sp = base_s + static_cast<size_t>(rt) * tile_s_stride;

        for (int half = 0; half < 2; ++half) {
            const int h_off = row_off + (half << 3);
            const int h_rem = nrows - h_off;
            if (h_rem <= 0) break;
            __m256 y[M];
            alignas(32) float tmp[8]{};
            __m256 vb = _mm256_setzero_ps();
            if (bias) {
                if (h_rem >= 8) vb = _mm256_loadu_ps(bias + h_off);
                else {
                    std::memset(tmp, 0, sizeof(tmp));
                    std::memcpy(tmp, bias + h_off, static_cast<size_t>(h_rem) * sizeof(float));
                    vb = _mm256_load_ps(tmp);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (add) {
                    if (h_rem >= 8) {
                        y[m] = _mm256_add_ps(_mm256_loadu_ps(ys[m] + h_off), vb);
                    } else {
                        std::memset(tmp, 0, sizeof(tmp));
                        std::memcpy(tmp, ys[m] + h_off, static_cast<size_t>(h_rem) * sizeof(float));
                        y[m] = _mm256_add_ps(_mm256_load_ps(tmp), vb);
                    }
                } else {
                    y[m] = vb;
                }
            }
            const uint8_t * wph = wp + (half << 5);
            const float *   sph = sp + (half << 3);
            for (int b = 0; b < nb; ++b) {
                __m256i a[M];
                const int32_t * x32[M];
                for (int m = 0; m < M; ++m) {
                    a[m]   = _mm256_setzero_si256();
                    x32[m] = reinterpret_cast<const int32_t *>(qx[m].qs + (b << 5));
                }
                for (int g = 0; g < 8; ++g) {
                    const __m256i vw = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wph)), sign80);
                    wph += 64;
                    for (int m = 0; m < M; ++m) {
                        const __m256i vx  = _mm256_set1_epi32(x32[m][g]);
                        const __m256i ax  = _mm256_abs_epi8(vx);
                        const __m256i sw  = _mm256_sign_epi8(vw, vx);
                        const __m256i p16 = _mm256_maddubs_epi16(ax, sw);
                        a[m] = _mm256_add_epi32(a[m], _mm256_madd_epi16(p16, ones16));
                    }
                }
                const __m256 ws = _mm256_loadu_ps(sph);
                sph += 16;
                for (int m = 0; m < M; ++m) {
                    const __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(qx[m].scales[b]));
                    y[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[m]), sc, y[m]);
                }
            }
            if (h_rem >= 8) {
                for (int m = 0; m < M; ++m) _mm256_storeu_ps(ys[m] + h_off, y[m]);
            } else {
                for (int m = 0; m < M; ++m) {
                    _mm256_store_ps(tmp, y[m]);
                    std::memcpy(ys[m] + h_off, tmp, static_cast<size_t>(h_rem) * sizeof(float));
                }
            }
            (void) rem;
        }
    }
}

static void matmat_q8_p16_avx2(const WeightMat & w, int r0, int nrows, int M,
                               const QuantVecQ8 * qx,
                               const float * bias, float * const * ys, bool add) noexcept {
    int off = 0;
    while (off < M) {
        const int take = std::min(4, M - off);
        switch (take) {
            case 4: matmat_q8_p16_avx2_m<4>(w, r0, nrows, qx + off, bias, ys + off, add); break;
            case 3: matmat_q8_p16_avx2_m<3>(w, r0, nrows, qx + off, bias, ys + off, add); break;
            case 2: matmat_q8_p16_avx2_m<2>(w, r0, nrows, qx + off, bias, ys + off, add); break;
            default: matmat_q8_p16_avx2_m<1>(w, r0, nrows, qx + off, bias, ys + off, add); break;
        }
        off += take;
    }
}
#endif

static void matmat_q8_p16_scalar(const WeightMat & w, int r0, int nrows, int M,
                                 const QuantVecQ8 * qx,
                                 const float * bias, float * const * ys, bool add) noexcept {
    const int nb = w.cols >> 5;
    const int rt0 = r0 >> 4;
    const int n_tiles = (nrows + 15) >> 4;
    const size_t tile_w_stride = static_cast<size_t>(nb) * 512u;
    const size_t tile_s_stride = static_cast<size_t>(nb) * 16u;
    const uint8_t * base_w = w.q8_p16.data() + static_cast<size_t>(rt0) * tile_w_stride;
    const float *   base_s = w.q8_p16_scales.data() + static_cast<size_t>(rt0) * tile_s_stride;
    for (int rt = 0; rt < n_tiles; ++rt) {
        const int row_off = rt << 4;
        const int lim = std::min(16, nrows - row_off);
        const uint8_t * wp = base_w + static_cast<size_t>(rt) * tile_w_stride;
        const float *   sp = base_s + static_cast<size_t>(rt) * tile_s_stride;
        float acc[8][16];
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < lim; ++r) {
                float v = bias ? bias[row_off + r] : 0.0f;
                if (add) v += ys[m][row_off + r];
                acc[m][r] = v;
            }
        }
        for (int b = 0; b < nb; ++b) {
            int32_t dot[8][16]{};
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < lim; ++r) {
                    const uint8_t * wr = wp + r * 4;
                    const int w0 = static_cast<int>(wr[0]) - 128;
                    const int w1 = static_cast<int>(wr[1]) - 128;
                    const int w2 = static_cast<int>(wr[2]) - 128;
                    const int w3 = static_cast<int>(wr[3]) - 128;
                    for (int m = 0; m < M; ++m) {
                        const int8_t * xm = qx[m].qs + (b << 5) + (g << 2);
                        dot[m][r] += w0 * xm[0] + w1 * xm[1] + w2 * xm[2] + w3 * xm[3];
                    }
                }
                wp += 64;
            }
            for (int m = 0; m < M; ++m) {
                const float xs = qx[m].scales[b];
                for (int r = 0; r < lim; ++r) {
                    acc[m][r] += static_cast<float>(dot[m][r]) * (sp[r] * xs);
                }
            }
            sp += 16;
        }
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < lim; ++r) ys[m][row_off + r] = acc[m][r];
        }
    }
}

// Batched F32 GEMM: shares each weight row load across M vectors (1..8)
#if LV_VOXLOCK_HAVE_AVX512_VNNI
template <int M>
LV_VOXLOCK_AVX512_ATTR
static void matmat_f32_avx512_m(const WeightMat & w, int r0, int nrows,
                                const float * const * xs,
                                const float * bias, float * const * ys, bool add) noexcept {
    const int cols = w.cols;
    for (int r = 0; r < nrows; ++r) {
        const float * wp = w.f32.data() + static_cast<size_t>(r0 + r) * static_cast<size_t>(cols);
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= cols; k += 16) {
            const __m512 vw = _mm512_loadu_ps(wp + k);
            for (int m = 0; m < M; ++m) {
                acc[m] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(xs[m] + k), acc[m]);
            }
        }
        const float bv = bias ? bias[r] : 0.0f;
        for (int m = 0; m < M; ++m) {
            float s = _mm512_reduce_add_ps(acc[m]) + bv;
            for (int j = k; j < cols; ++j) s += wp[j] * xs[m][j];
            ys[m][r] = add ? (ys[m][r] + s) : s;
        }
    }
}
#endif

static void matmat_f32_range(const WeightMat & w, int r0, int nrows, int M,
                             const float * const * xs,
                             const float * bias, float * const * ys, bool use_simd, bool add) noexcept {
#if LV_VOXLOCK_HAVE_AVX512_VNNI
    if (use_simd && M >= 2 && w.cols >= 16 && voxlock_has_avx512_vnni()) {
        int off = 0;
        while (off < M) {
            const int take = std::min(8, M - off);
            switch (take) {
                case 8: matmat_f32_avx512_m<8>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 4: matmat_f32_avx512_m<4>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 3: matmat_f32_avx512_m<3>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 2: matmat_f32_avx512_m<2>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 5: matmat_f32_avx512_m<5>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 6: matmat_f32_avx512_m<6>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                case 7: matmat_f32_avx512_m<7>(w, r0, nrows, xs + off, bias, ys + off, add); break;
                default: matmat_f32_avx512_m<1>(w, r0, nrows, xs + off, bias, ys + off, add); break;
            }
            off += take;
        }
        return;
    }
#endif
    const int cols = w.cols;
    for (int r = 0; r < nrows; ++r) {
        const float * rowp = w.f32.data() + static_cast<size_t>(r0 + r) * static_cast<size_t>(cols);
        const float bv = bias ? bias[r] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float v = dot_f32_simd(rowp, xs[m], cols, use_simd) + bv;
            ys[m][r] = add ? (ys[m][r] + v) : v;
        }
    }
}

inline void matmat_q8_range(const WeightMat & w, int r0, int nrows, int M,
                            const QuantVecQ8 * qx,
                            const float * bias, float * const * ys, bool use_simd, bool add) noexcept {
    if (w.is_p16) {
        if (use_simd) {
#if LV_VOXLOCK_HAVE_AVX512_VNNI
            if (voxlock_has_avx512_vnni()) {
                matmat_q8_p16_avx512(w, r0, nrows, M, qx, bias, ys, add);
                return;
            }
#endif
#if defined(__AVX2__)
            matmat_q8_p16_avx2(w, r0, nrows, M, qx, bias, ys, add);
            return;
#endif
        }
        matmat_q8_p16_scalar(w, r0, nrows, M, qx, bias, ys, add);
        return;
    }
    for (int m = 0; m < M; ++m) {
        matvec_q8_range(w, r0, nrows, qx[m], bias, ys[m], use_simd, add);
    }
}

// Compute Y[m] = W[r0..r0+nrows] @ X[m] + bias for M vectors (1 <= M <= 8).
void matmat_range(const WeightMat & w, int r0, int nrows, int M,
                  const float * const * xs, const float * bias, float * const * ys,
                  bool use_simd, bool add = false, const QuantVecQ8 * pre_q = nullptr) noexcept {
    if (w.is_q8) {
        QuantVecQ8 local_q[8];
        const QuantVecQ8 * q = pre_q;
        if (!q) {
            for (int m = 0; m < M; ++m) quantize_vec_q8(xs[m], w.cols, local_q[m], use_simd);
            q = local_q;
        }
        matmat_q8_range(w, r0, nrows, M, q, bias, ys, use_simd, add);
        return;
    }
    matmat_f32_range(w, r0, nrows, M, xs, bias, ys, use_simd, add);
}

inline void matmat(const WeightMat & w, int M,
                   const float * const * xs, const float * bias, float * const * ys,
                   bool use_simd, bool add = false, const QuantVecQ8 * pre_q = nullptr) noexcept {
    matmat_range(w, 0, w.rows, M, xs, bias, ys, use_simd, add, pre_q);
}

inline void matmat_band(const WeightMat & w, int band, int rows_per_band, int M,
                        const float * const * xs, const float * bias, float * const * ys,
                        bool use_simd, const QuantVecQ8 * pre_q = nullptr) noexcept {
    matmat_range(w, band * rows_per_band, rows_per_band, M, xs, bias, ys, use_simd, false, pre_q);
}

// Compute y = W @ x + bias (or accumulate when add=true).
void matvec(const WeightMat & w, const float * x, const float * bias, float * y,
            bool use_simd, bool add = false, const QuantVecQ8 * pre_q = nullptr) {
    const float * xs[1] = {x};
    float * ys[1] = {y};
    matmat_range(w, 0, w.rows, 1, xs, bias, ys, use_simd, add, pre_q);
}

// Compute slice matvec for a stacked [nband, rows_per_band, cols] matrix at band `band`.
void matvec_band(const WeightMat & w, int band, int rows_per_band, const float * x,
                 const float * bias, float * y, bool use_simd, const QuantVecQ8 * pre_q = nullptr) {
    const float * xs[1] = {x};
    float * ys[1] = {y};
    matmat_range(w, band * rows_per_band, rows_per_band, 1, xs, bias, ys, use_simd, false, pre_q);
}

// -----------------------------------------------------------------------------
// Fast Vectorized Activations (LSTM gates & BandMasker tanh, <3e-7 max err)
// -----------------------------------------------------------------------------

#if LV_VOXLOCK_HAVE_AVX512_VNNI
LV_VOXLOCK_AVX512_INLINE_ATTR
static inline __m512 fast_exp_avx512(__m512 x) noexcept {
    const __m512 lo = _mm512_set1_ps(-87.3f);
    const __m512 hi = _mm512_set1_ps(88.3f);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_h = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_l = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r  = _mm512_fnmadd_ps(fx, ln2_l, _mm512_fnmadd_ps(fx, ln2_h, x));
    __m512 p = _mm512_set1_ps(1.3981999507e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i n = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(n));
}

LV_VOXLOCK_AVX512_INLINE_ATTR
static inline __m512 fast_sigmoid_avx512(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

LV_VOXLOCK_AVX512_INLINE_ATTR
static inline __m512 fast_tanh_avx512(__m512 x) noexcept {
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000u)));
    const __m512 abs_mask  = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 one       = _mm512_set1_ps(1.0f);
    const __m512 sgn       = _mm512_and_ps(x, sign_mask);
    const __m512 ax        = _mm512_min_ps(_mm512_and_ps(x, abs_mask), _mm512_set1_ps(10.0f));
    const __m512 e         = fast_exp_avx512(_mm512_mul_ps(ax, _mm512_set1_ps(-2.0f)));
    const __m512 t         = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    return _mm512_or_ps(t, sgn);
}

LV_VOXLOCK_AVX512_ATTR
static void lstm_step_avx512(const float * gates, float * c, float * h, int H) noexcept {
    const float * gi = gates;
    const float * gf = gates + H;
    const float * gg = gates + 2 * H;
    const float * go = gates + 3 * H;
    for (int i = 0; i < H; i += 16) {
        const __m512 ig = fast_sigmoid_avx512(_mm512_loadu_ps(gi + i));
        const __m512 fg = fast_sigmoid_avx512(_mm512_loadu_ps(gf + i));
        const __m512 cg = fast_tanh_avx512(_mm512_loadu_ps(gg + i));
        const __m512 og = fast_sigmoid_avx512(_mm512_loadu_ps(go + i));
        const __m512 nc = _mm512_fmadd_ps(fg, _mm512_loadu_ps(c + i), _mm512_mul_ps(ig, cg));
        _mm512_storeu_ps(c + i, nc);
        _mm512_storeu_ps(h + i, _mm512_mul_ps(og, fast_tanh_avx512(nc)));
    }
}

LV_VOXLOCK_AVX512_ATTR
static void tanh_inplace_avx512(float * y, int n) noexcept {
    for (int i = 0; i < n; i += 16) {
        _mm512_storeu_ps(y + i, fast_tanh_avx512(_mm512_loadu_ps(y + i)));
    }
}
#endif

#if defined(__AVX2__)
static inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r  = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x));
    __m256 p = _mm256_set1_ps(1.3981999507e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(n));
}

static inline __m256 fast_sigmoid_avx2(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

static inline __m256 fast_tanh_avx2(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 sgn       = _mm256_and_ps(x, sign_mask);
    const __m256 ax        = _mm256_min_ps(_mm256_and_ps(x, abs_mask), _mm256_set1_ps(10.0f));
    const __m256 e         = fast_exp_avx2(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
    const __m256 t         = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    return _mm256_or_ps(t, sgn);
}

static void lstm_step_avx2(const float * gates, float * c, float * h, int H) noexcept {
    const float * gi = gates;
    const float * gf = gates + H;
    const float * gg = gates + 2 * H;
    const float * go = gates + 3 * H;
    for (int i = 0; i < H; i += 8) {
        const __m256 ig = fast_sigmoid_avx2(_mm256_loadu_ps(gi + i));
        const __m256 fg = fast_sigmoid_avx2(_mm256_loadu_ps(gf + i));
        const __m256 cg = fast_tanh_avx2(_mm256_loadu_ps(gg + i));
        const __m256 og = fast_sigmoid_avx2(_mm256_loadu_ps(go + i));
        const __m256 nc = _mm256_fmadd_ps(fg, _mm256_loadu_ps(c + i), _mm256_mul_ps(ig, cg));
        _mm256_storeu_ps(c + i, nc);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(og, fast_tanh_avx2(nc)));
    }
}

static void tanh_inplace_avx2(float * y, int n) noexcept {
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(y + i, fast_tanh_avx2(_mm256_loadu_ps(y + i)));
    }
}
#endif

inline void lstm_step_fast(const float * gates, float * c, float * h, int H, bool use_simd) noexcept {
    if (use_simd) {
#if LV_VOXLOCK_HAVE_AVX512_VNNI
        if ((H & 15) == 0 && voxlock_has_avx512_vnni()) {
            lstm_step_avx512(gates, c, h, H);
            return;
        }
#endif
#if defined(__AVX2__)
        if ((H & 7) == 0) {
            lstm_step_avx2(gates, c, h, H);
            return;
        }
#endif
    }
    for (int i = 0; i < H; ++i) {
        const float ig = sigmoid_f(gates[i]);
        const float fg = sigmoid_f(gates[H + i]);
        const float gg = std::tanh(gates[2 * H + i]);
        const float og = sigmoid_f(gates[3 * H + i]);
        c[i] = fg * c[i] + ig * gg;
        h[i] = og * std::tanh(c[i]);
    }
}

inline void tanh_inplace_fast(float * y, int n, bool use_simd) noexcept {
    if (use_simd) {
#if LV_VOXLOCK_HAVE_AVX512_VNNI
        if ((n & 15) == 0 && voxlock_has_avx512_vnni()) {
            tanh_inplace_avx512(y, n);
            return;
        }
#endif
#if defined(__AVX2__)
        if ((n & 7) == 0) {
            tanh_inplace_avx2(y, n);
            return;
        }
#endif
    }
    for (int i = 0; i < n; ++i) y[i] = std::tanh(y[i]);
}

inline void layer_norm_vec(const float * x, float * y, const float * g, const float * b, int n, float eps) noexcept {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += x[i];
    const float mu = sum / static_cast<float>(n);
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = x[i] - mu;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(var / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) {
        y[i] = (x[i] - mu) * inv * g[i] + b[i];
    }
}

// Persistent zero-idle-CPU worker pool (eliminates 15 OS std::thread spawns per chunk)
class VoxLockPool {
public:
    VoxLockPool() = default;
    ~VoxLockPool() { shutdown(); }
    VoxLockPool(const VoxLockPool &) = delete;
    VoxLockPool & operator=(const VoxLockPool &) = delete;

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (workers_.empty()) return;
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        stop_ = false;
    }

    template <typename Fn>
    void parallel_for(int n, int n_threads, Fn && fn) {
        if (n <= 1 || n_threads <= 1) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        std::unique_lock<std::mutex> call_lk(call_mu_, std::try_to_lock);
        if (!call_lk.owns_lock()) {
            // Concurrent caller fallback: run inline rather than blocking
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        const int want_total = std::min(n, n_threads);
        const int want_bg    = want_total - 1;
        ensure_workers(n_threads - 1);

        struct TaskView {
            const Fn * fn;
            int n;
            int total_workers;
        } tv{&fn, n, want_total};

        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = [&tv](int tid) {
                const int b = (tid * tv.n) / tv.total_workers;
                const int e = ((tid + 1) * tv.n) / tv.total_workers;
                for (int i = b; i < e; ++i) (*tv.fn)(i);
            };
            active_bg_ = want_bg;
            done_bg_   = 0;
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread executes worker 0 slice
        const int e0 = n / want_total;
        for (int i = 0; i < e0; ++i) fn(i);

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_bg_ >= active_bg_; });
        cur_fn_ = nullptr;
    }

private:
    void ensure_workers(int bg_count) {
        if (static_cast<int>(workers_.size()) >= bg_count) return;
        std::lock_guard<std::mutex> lk(mu_);
        while (static_cast<int>(workers_.size()) < bg_count) {
            const int tid = static_cast<int>(workers_.size()) + 1;
            workers_.emplace_back([this, tid]() {
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void(int)> fn_copy;
                    int my_active = 0;
                    {
                        std::unique_lock<std::mutex> ul(mu_);
                        cv_work_.wait(ul, [&]() { return stop_ || gen_ != my_gen; });
                        if (stop_) return;
                        my_gen    = gen_;
                        my_active = active_bg_;
                        if (tid <= my_active) fn_copy = cur_fn_;
                    }
                    if (fn_copy) {
                        fn_copy(tid);
                        std::lock_guard<std::mutex> ul(mu_);
                        if (++done_bg_ >= active_bg_) cv_done_.notify_one();
                    }
                }
            });
        }
    }

    std::mutex               call_mu_;
    std::mutex               mu_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    std::vector<std::thread> workers_;
    std::function<void(int)> cur_fn_;
    uint64_t                 gen_       = 0;
    int                      active_bg_ = 0;
    int                      done_bg_   = 0;
    bool                     stop_      = false;
};

template <typename Fn>
void parallel_for(int n, int n_threads, Fn && fn) {
    if (n <= 1 || n_threads <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const int workers = std::min(n, n_threads);
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(workers - 1));
    for (int t = 1; t < workers; ++t) {
        const int b = (t * n) / workers;
        const int e = ((t + 1) * n) / workers;
        ths.emplace_back([b, e, &fn]() {
            for (int i = b; i < e; ++i) fn(i);
        });
    }
    const int e0 = n / workers;
    for (int i = 0; i < e0; ++i) fn(i);
    for (auto & th : ths) th.join();
}

// Generic GGUF tensor reader -> float32 vector (supports F32, F16, Q8_0)
std::vector<float> read_tensor_f32(std::ifstream & ifs, size_t data_off,
                                   const gguf_context * gctx, ggml_context * meta_ctx,
                                   const std::string & name) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) throw std::runtime_error("VoxLock: missing tensor " + name);
    ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
    const size_t n_elem = static_cast<size_t>(ggml_nelements(t));
    const size_t off    = data_off + gguf_get_tensor_offset(gctx, tid);
    const size_t sz     = gguf_get_tensor_size(gctx, tid);
    std::vector<uint8_t> raw(sz);
    ifs.seekg(static_cast<std::streamoff>(off));
    ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(sz));

    std::vector<float> out(n_elem);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), n_elem * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
    } else if (t->type == GGML_TYPE_Q8_0) {
        const size_t nb = n_elem / 32u;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t * blk = raw.data() + b * 34u;
            ggml_fp16_t d16;
            std::memcpy(&d16, blk, 2);
            const float d = ggml_fp16_to_fp32(d16);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            for (size_t i = 0; i < 32u; ++i) out[b * 32u + i] = static_cast<float>(qs[i]) * d;
        }
    } else {
        throw std::runtime_error("VoxLock: unsupported tensor type for " + name);
    }
    return out;
}

// Load a 2D/3D weight matrix directly into WeightMat (Pack16 Q8_0 when use_pack16=true).
WeightMat read_weight_mat(std::ifstream & ifs, size_t data_off,
                          const gguf_context * gctx, ggml_context * meta_ctx,
                          const std::string & name, bool use_pack16 = true) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) throw std::runtime_error("VoxLock: missing tensor " + name);
    ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
    WeightMat wm;
    wm.cols = static_cast<int>(t->ne[0]);
    wm.rows = static_cast<int>(ggml_nelements(t) / t->ne[0]);
    wm.rows_pad = (wm.rows + 15) & ~15;

    if (t->type == GGML_TYPE_Q8_0 && (wm.cols % 32 == 0)) {
        const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
        const size_t sz  = gguf_get_tensor_size(gctx, tid);
        std::vector<uint8_t> raw(sz);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(sz));

        const int nb = wm.cols >> 5;
        const size_t n_blocks = static_cast<size_t>(wm.rows) * static_cast<size_t>(nb);
        wm.is_q8 = true;
        if (use_pack16) {
            wm.is_p16 = true;
            const size_t n_tiles = static_cast<size_t>(wm.rows_pad >> 4);
            wm.q8_p16.assign(n_tiles * static_cast<size_t>(nb) * 512u, 128u);
            wm.q8_p16_scales.assign(n_tiles * static_cast<size_t>(nb) * 16u, 0.0f);
            for (int r = 0; r < wm.rows; ++r) {
                const size_t rt = static_cast<size_t>(r >> 4);
                const size_t rl = static_cast<size_t>(r & 15);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * blk = raw.data() + (static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 34u;
                    ggml_fp16_t d16;
                    std::memcpy(&d16, blk, 2);
                    wm.q8_p16_scales[(rt * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 16u + rl] = ggml_fp16_to_fp32(d16);
                    const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
                    uint8_t * tile_b = wm.q8_p16.data() + (rt * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 512u;
                    for (int g = 0; g < 8; ++g) {
                        uint8_t * dst4 = tile_b + static_cast<size_t>(g) * 64u + rl * 4u;
                        for (int k = 0; k < 4; ++k) {
                            const int qv = std::max(-127, static_cast<int>(qs[g * 4 + k]));
                            dst4[k] = static_cast<uint8_t>(qv + 128);
                        }
                    }
                }
            }
        } else {
            wm.is_p16 = false;
            wm.q8_scales.resize(n_blocks);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            wm.q8_u8.resize(static_cast<size_t>(wm.rows) * static_cast<size_t>(wm.cols));
#else
            wm.q8_qs.resize(static_cast<size_t>(wm.rows) * static_cast<size_t>(wm.cols));
#endif
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t * blk = raw.data() + b * 34u;
                ggml_fp16_t d16;
                std::memcpy(&d16, blk, 2);
                wm.q8_scales[b] = ggml_fp16_to_fp32(d16);
                const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                for (size_t i = 0; i < 32u; ++i) {
                    wm.q8_u8[b * 32u + i] = static_cast<uint8_t>(static_cast<int>(qs[i]) + 128);
                }
#else
                std::memcpy(wm.q8_qs.data() + b * 32u, qs, 32u);
#endif
            }
        }
    } else {
        wm.is_q8  = false;
        wm.is_p16 = false;
        wm.f32    = read_tensor_f32(ifs, data_off, gctx, meta_ctx, name);
    }
    return wm;
}

} // namespace

// -----------------------------------------------------------------------------
// VoxLockModel::Impl
// -----------------------------------------------------------------------------

struct VoxLockModel::Impl {
    VoxLockConfig cfg;
    bool          loaded      = false;
    bool          use_simd    = true;
    bool          use_opt     = true;
    int           cpu_threads = 4;
    std::string   bname       = "CPU";
    size_t        wbytes      = 0;
    mutable VoxLockPool pool;

    template <typename Fn>
    void run_for(int n, Fn && fn) const {
        if (use_opt) {
            pool.parallel_for(n, cpu_threads, std::forward<Fn>(fn));
        } else {
            parallel_for(n, cpu_threads, std::forward<Fn>(fn));
        }
    }

    Fft512             fft;
    std::vector<float> hann512;
    std::vector<float> hann512_sq;
    std::vector<float> hamming400;
    std::vector<float> fbank_mel; // [80 * 257]
    std::vector<int>   mel_kbeg;
    std::vector<int>   mel_kend;
    std::array<int, kNBand> band_off{};

    // ECAPA_TDNN layers 1..4
    std::vector<float> ecapa_l1_w; // [512, 80, 5]
    std::vector<float> ecapa_l1_b;
    std::vector<float> ecapa_l1_bn_s;
    std::vector<float> ecapa_l1_bn_b;

    struct EcapaBlock {
        WeightMat          c0_w; // [512, 512]
        std::vector<float> c0_b, bn0_s, bn0_b;
        struct Res2Sub {
            std::vector<float> w; // [64, 64, 3]
            std::vector<float> b, s, sh;
        };
        std::array<Res2Sub, 7> r2;
        WeightMat          c2_w; // [512, 512]
        std::vector<float> c2_b, bn2_s, bn2_b;
        std::vector<float> se_w1, se_b1, se_w2, se_b2;
    };
    std::array<EcapaBlock, 3> ecapa_blocks; // layers 2, 3, 4 (dilations 2, 3, 4)

    // CrossFuse + Multiply Fusion
    WeightMat          fuse_lw; // [32*128, 512]
    std::vector<float> fuse_lb; // [32*128]
    WeightMat          fuse_wq; // [128, 128]
    std::vector<float> fuse_bq; // [128]
    WeightMat          fuse_wkv;// [256, 128]
    std::vector<float> fuse_bkv;// [256]
    WeightMat          fuse_wo; // [128, 128]
    std::vector<float> fuse_bo; // [128]

    // SubbandNorm (32 bands)
    struct SubbandW {
        std::vector<float> ln_w, ln_b;
        WeightMat          proj_w; // [128, 3*bw]
        std::vector<float> proj_b; // [128]
    };
    std::array<SubbandW, kNBand> sub;

    // 6-Repeat BSRNN Separator
    struct SepBlock {
        std::vector<float> trnn_norm_w, trnn_norm_b;
        WeightMat          trnn_w_ih, trnn_w_hh;
        std::vector<float> trnn_b;
        WeightMat          trnn_proj_w;
        std::vector<float> trnn_proj_b;

        std::vector<float> frnn_norm_w, frnn_norm_b;
        WeightMat          frnn_fwd_w_ih, frnn_fwd_w_hh;
        std::vector<float> frnn_fwd_b;
        WeightMat          frnn_rev_w_ih, frnn_rev_w_hh;
        std::vector<float> frnn_rev_b;
        WeightMat          frnn_proj_w;
        std::vector<float> frnn_proj_b;
    };
    std::array<SepBlock, 6> sep;

    // BandMasker (32 bands)
    std::vector<float> mask_ln_w; // [32*128]
    std::vector<float> mask_ln_b; // [32*128]
    WeightMat          mask_w1;   // [32*512, 128]
    std::vector<float> mask_c1;   // [32*512]
    WeightMat          mask_w3;   // [32*512, 512]
    std::vector<float> mask_c3;   // [32*512]
    std::array<WeightMat, kNBand>          mask_w5; // [4*bw, 512]
    std::array<std::vector<float>, kNBand> mask_c5; // [4*bw]

    void init_windows() {
        hann512.resize(kNFft);
        hann512_sq.resize(kNFft);
        for (int i = 0; i < kNFft; ++i) {
            const float w = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kNFft)));
            hann512[static_cast<size_t>(i)]    = w;
            hann512_sq[static_cast<size_t>(i)] = w * w;
        }
        hamming400.resize(400);
        for (int i = 0; i < 400; ++i) {
            hamming400[static_cast<size_t>(i)] =
                0.54f - 0.46f * std::cos(2.0f * kPi * static_cast<float>(i) / 399.0f);
        }
        int off = 0;
        for (int b = 0; b < kNBand; ++b) {
            band_off[static_cast<size_t>(b)] = off;
            off += kBandWidths[static_cast<size_t>(b)];
        }
        mel_kbeg.assign(80, 0);
        mel_kend.assign(80, 0);
        for (int m = 0; m < 80; ++m) {
            const float * row = fbank_mel.data() + static_cast<size_t>(m) * kNFreq;
            int b = 0;
            while (b < kNFreq && row[b] == 0.0f) ++b;
            int e = kNFreq;
            while (e > b && row[e - 1] == 0.0f) --e;
            mel_kbeg[static_cast<size_t>(m)] = b;
            mel_kend[static_cast<size_t>(m)] = e;
        }
    }

    // ConvSTFT matching export_onnx.py: [n_samp] -> re, im [257, n_frames] (freq-major!)
    void compute_stft(const float * wav, size_t n_samp,
                      std::vector<float> & re_out, std::vector<float> & im_out, int & n_frames) const {
        if (n_samp < static_cast<size_t>(kNFft)) {
            n_frames = 0;
            re_out.clear();
            im_out.clear();
            return;
        }
        n_frames = static_cast<int>((n_samp - static_cast<size_t>(kNFft)) / static_cast<size_t>(kHop) + 1);
        re_out.resize(static_cast<size_t>(kNFreq) * static_cast<size_t>(n_frames));
        im_out.resize(static_cast<size_t>(kNFreq) * static_cast<size_t>(n_frames));

        parallel_for(n_frames, cpu_threads, [&](int t) {
            float re[kNFft];
            float im[kNFft];
            const float * src = wav + static_cast<size_t>(t) * static_cast<size_t>(kHop);
            for (int i = 0; i < kNFft; ++i) {
                re[i] = src[i] * hann512[static_cast<size_t>(i)];
                im[i] = 0.0f;
            }
            fft.forward(re, im);
            for (int f = 0; f < kNFreq; ++f) {
                re_out[static_cast<size_t>(f) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] = re[f];
                im_out[static_cast<size_t>(f) * static_cast<size_t>(n_frames) + static_cast<size_t>(t)] = im[f];
            }
        });
    }

    // Exact KaldiFbank from export_onnx.py -> [M, 80] (time-major)
    void compute_kaldi_fbank(const float * wav, size_t n_samp, std::vector<float> & out, int & n_frames) const {
        if (n_samp < 400) {
            n_frames = 0;
            out.clear();
            return;
        }
        n_frames = static_cast<int>((n_samp - 400u) / 160u + 1u);
        out.resize(static_cast<size_t>(n_frames) * 80u);
        constexpr float eps = std::numeric_limits<float>::epsilon();

        parallel_for(n_frames, cpu_threads, [&](int t) {
            float fr[400];
            const float * src = wav + static_cast<size_t>(t) * 160u;
            double mean = 0.0;
            for (int i = 0; i < 400; ++i) {
                fr[i] = src[i] * 32768.0f;
                mean += fr[i];
            }
            const float mf = static_cast<float>(mean / 400.0);
            for (int i = 0; i < 400; ++i) fr[i] -= mf;

            // Pre-emphasis: prev = [fr[0], fr[0..398]], fr = fr - 0.97 * prev
            for (int i = 399; i > 0; --i) fr[i] -= 0.97f * fr[i - 1];
            fr[0] *= 0.03f;

            float re[512];
            float im[512];
            for (int i = 0; i < 400; ++i) {
                re[i] = fr[i] * hamming400[static_cast<size_t>(i)];
                im[i] = 0.0f;
            }
            for (int i = 400; i < 512; ++i) { re[i] = 0.0f; im[i] = 0.0f; }
            fft.forward(re, im);

            float power[kNFreq];
            for (int k = 0; k < kNFreq; ++k) power[k] = re[k] * re[k] + im[k] * im[k];

            float * dst = out.data() + static_cast<size_t>(t) * 80u;
            for (int m = 0; m < 80; ++m) {
                const float * row = fbank_mel.data() + static_cast<size_t>(m) * kNFreq;
                float acc = 0.0f;
                for (int k = mel_kbeg[static_cast<size_t>(m)]; k < mel_kend[static_cast<size_t>(m)]; ++k) {
                    acc += row[k] * power[k];
                }
                dst[m] = std::log(std::max(acc, eps));
            }
        });

        // CMN across time
        for (int m = 0; m < 80; ++m) {
            double s = 0.0;
            for (int t = 0; t < n_frames; ++t) s += out[static_cast<size_t>(t) * 80u + static_cast<size_t>(m)];
            const float mu = static_cast<float>(s / static_cast<double>(n_frames));
            for (int t = 0; t < n_frames; ++t) out[static_cast<size_t>(t) * 80u + static_cast<size_t>(m)] -= mu;
        }
    }

    // ECAPA_TDNN_GLOB_c512 layers 1..4 -> out4 [T, 512] (time-major!)
    std::vector<float> run_ecapa_out4(const float * fbank, int T) const {
        // Layer 1: Conv1d(80 -> 512, k=5, pad=2) -> ReLU -> BN
        std::vector<float> x(static_cast<size_t>(T) * 512u, 0.0f);
        parallel_for(T, cpu_threads, [&](int t) {
            float * out_t = x.data() + static_cast<size_t>(t) * 512u;
            for (int oc = 0; oc < 512; ++oc) {
                float acc = ecapa_l1_b[static_cast<size_t>(oc)];
                const float * w_oc = ecapa_l1_w.data() + static_cast<size_t>(oc) * 80u * 5u;
                for (int k = 0; k < 5; ++k) {
                    const int ti = t + k - 2;
                    if (ti < 0 || ti >= T) continue;
                    const float * src = fbank + static_cast<size_t>(ti) * 80u;
                    for (int ic = 0; ic < 80; ++ic) {
                        acc += w_oc[static_cast<size_t>(ic) * 5u + static_cast<size_t>(k)] * src[ic];
                    }
                }
                const float r = acc > 0.0f ? acc : 0.0f;
                out_t[oc] = r * ecapa_l1_bn_s[static_cast<size_t>(oc)] + ecapa_l1_bn_b[static_cast<size_t>(oc)];
            }
        });

        constexpr int dilations[3] = {2, 3, 4};
        std::vector<float> h0(static_cast<size_t>(T) * 512u);
        std::vector<float> h1(static_cast<size_t>(T) * 512u);
        std::vector<float> h2(static_cast<size_t>(T) * 512u);

        for (int bi = 0; bi < 3; ++bi) {
            const auto & blk = ecapa_blocks[static_cast<size_t>(bi)];
            const int dil = dilations[bi];

            // 0: Conv1d(512->512, k=1) -> ReLU -> BN
            parallel_for(T, cpu_threads, [&](int t) {
                const float * in_t = x.data() + static_cast<size_t>(t) * 512u;
                float * out_t = h0.data() + static_cast<size_t>(t) * 512u;
                matvec(blk.c0_w, in_t, blk.c0_b.data(), out_t, use_simd);
                for (int c = 0; c < 512; ++c) {
                    const float r = out_t[c] > 0.0f ? out_t[c] : 0.0f;
                    out_t[c] = r * blk.bn0_s[static_cast<size_t>(c)] + blk.bn0_b[static_cast<size_t>(c)];
                }
            });

            // 1: Res2Conv1dReluBn (8 splits of 64ch, k=3, dilation=dil, pad=dil)
            // Split 7 is pass-through
            for (int t = 0; t < T; ++t) {
                std::memcpy(h1.data() + static_cast<size_t>(t) * 512u + 7u * 64u,
                            h0.data() + static_cast<size_t>(t) * 512u + 7u * 64u,
                            64u * sizeof(float));
            }
            std::vector<float> sp_in(static_cast<size_t>(T) * 64u);
            for (int s = 0; s < 7; ++s) {
                const auto & sub_c = blk.r2[static_cast<size_t>(s)];
                if (s == 0) {
                    for (int t = 0; t < T; ++t) {
                        std::memcpy(sp_in.data() + static_cast<size_t>(t) * 64u,
                                    h0.data() + static_cast<size_t>(t) * 512u, 64u * sizeof(float));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const float * prev = h1.data() + static_cast<size_t>(t) * 512u + static_cast<size_t>(s - 1) * 64u;
                        const float * cur  = h0.data() + static_cast<size_t>(t) * 512u + static_cast<size_t>(s) * 64u;
                        float * dst        = sp_in.data() + static_cast<size_t>(t) * 64u;
                        for (int c = 0; c < 64; ++c) dst[c] = prev[c] + cur[c];
                    }
                }
                parallel_for(T, cpu_threads, [&](int t) {
                    float * dst = h1.data() + static_cast<size_t>(t) * 512u + static_cast<size_t>(s) * 64u;
                    for (int oc = 0; oc < 64; ++oc) {
                        float acc = sub_c.b[static_cast<size_t>(oc)];
                        const float * w_oc = sub_c.w.data() + static_cast<size_t>(oc) * 64u * 3u;
                        for (int k = 0; k < 3; ++k) {
                            const int ti = t + (k - 1) * dil;
                            if (ti < 0 || ti >= T) continue;
                            const float * src = sp_in.data() + static_cast<size_t>(ti) * 64u;
                            for (int ic = 0; ic < 64; ++ic) {
                                acc += w_oc[static_cast<size_t>(ic) * 3u + static_cast<size_t>(k)] * src[ic];
                            }
                        }
                        const float r = acc > 0.0f ? acc : 0.0f;
                        dst[oc] = r * sub_c.s[static_cast<size_t>(oc)] + sub_c.sh[static_cast<size_t>(oc)];
                    }
                });
            }

            // 2: Conv1d(512->512, k=1) -> ReLU -> BN
            parallel_for(T, cpu_threads, [&](int t) {
                const float * in_t = h1.data() + static_cast<size_t>(t) * 512u;
                float * out_t = h2.data() + static_cast<size_t>(t) * 512u;
                matvec(blk.c2_w, in_t, blk.c2_b.data(), out_t, use_simd);
                for (int c = 0; c < 512; ++c) {
                    const float r = out_t[c] > 0.0f ? out_t[c] : 0.0f;
                    out_t[c] = r * blk.bn2_s[static_cast<size_t>(c)] + blk.bn2_b[static_cast<size_t>(c)];
                }
            });

            // 3: SE_Connect + Residual
            std::array<float, 512> mean_c{};
            for (int t = 0; t < T; ++t) {
                const float * src = h2.data() + static_cast<size_t>(t) * 512u;
                for (int c = 0; c < 512; ++c) mean_c[static_cast<size_t>(c)] += src[c];
            }
            const float inv_t = 1.0f / static_cast<float>(T);
            for (int c = 0; c < 512; ++c) mean_c[static_cast<size_t>(c)] *= inv_t;

            std::array<float, 128> se1{};
            for (int r = 0; r < 128; ++r) {
                const float v = dot_f32_simd(blk.se_w1.data() + static_cast<size_t>(r) * 512u,
                                             mean_c.data(), 512, use_simd) + blk.se_b1[static_cast<size_t>(r)];
                se1[static_cast<size_t>(r)] = v > 0.0f ? v : 0.0f;
            }
            std::array<float, 512> se2{};
            for (int r = 0; r < 512; ++r) {
                const float v = dot_f32_simd(blk.se_w2.data() + static_cast<size_t>(r) * 128u,
                                             se1.data(), 128, use_simd) + blk.se_b2[static_cast<size_t>(r)];
                se2[static_cast<size_t>(r)] = sigmoid_f(v);
            }
            for (int t = 0; t < T; ++t) {
                float * dst = x.data() + static_cast<size_t>(t) * 512u;
                const float * src = h2.data() + static_cast<size_t>(t) * 512u;
                for (int c = 0; c < 512; ++c) dst[c] += src[c] * se2[static_cast<size_t>(c)];
            }
        }
        return x; // [T, 512]
    }

    VoxLockEnrollment enroll(std::span<const float> ref_pcm, int sample_rate, const std::string & name) const {
        VoxLockEnrollment enr;
        enr.speaker_name = name;
        if (!loaded || ref_pcm.empty()) return enr;

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> wav16;
        std::span<const float> src = ref_pcm;
        if (sample_rate != cfg.sample_rate && sample_rate > 0) {
            wav16 = dsp::resample_sinc(ref_pcm, static_cast<uint32_t>(sample_rate), static_cast<uint32_t>(cfg.sample_rate));
            src = wav16;
        }

        // Reflect pad by 256 samples on both ends (matches torch.stft center=True)
        const size_t N = src.size();
        std::vector<float> padded(N + 512u);
        for (size_t i = 0; i < 256u; ++i) {
            const size_t idx = (N > 1) ? std::min(N - 1, 256u - i) : 0u;
            padded[i] = src[idx];
        }
        std::memcpy(padded.data() + 256u, src.data(), N * sizeof(float));
        for (size_t i = 0; i < 256u; ++i) {
            const size_t idx = (N > 1) ? (N > 2 + i ? N - 2 - i : 0u) : 0u;
            padded[256u + N + i] = src[idx];
        }

        std::vector<float> re, im;
        int Fe = 0;
        compute_stft(padded.data(), padded.size(), re, im, Fe);
        enr.n_stft_frames = Fe;
        enr.enroll_n.resize(static_cast<size_t>(kNFreq) * static_cast<size_t>(Fe));
        // F.normalize(mag, p=2, dim=1): L2 norm along freq axis per time frame t
        for (int t = 0; t < Fe; ++t) {
            double sq = 0.0;
            for (int f = 0; f < kNFreq; ++f) {
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(Fe) + static_cast<size_t>(t);
                const float m = std::sqrt(re[idx] * re[idx] + im[idx] * im[idx]);
                enr.enroll_n[idx] = m;
                sq += static_cast<double>(m) * static_cast<double>(m);
            }
            const float inv = 1.0f / static_cast<float>(std::max(std::sqrt(sq), 1e-12));
            for (int f = 0; f < kNFreq; ++f) {
                enr.enroll_n[static_cast<size_t>(f) * static_cast<size_t>(Fe) + static_cast<size_t>(t)] *= inv;
            }
        }

        // Kaldi fbank -> ECAPA out4 [Fc, 512]
        std::vector<float> fb;
        int Fc = 0;
        compute_kaldi_fbank(src.data(), src.size(), fb, Fc);
        enr.n_ctx_frames = Fc;
        const auto e = run_ecapa_out4(fb.data(), Fc); // [Fc, 512]

        // Pre-project per-band K [32, 2, 64, Fc] and V [32, 2, Fc, 64]
        enr.k.resize(static_cast<size_t>(kNBand) * 2u * 64u * static_cast<size_t>(Fc));
        enr.v.resize(static_cast<size_t>(kNBand) * 2u * static_cast<size_t>(Fc) * 64u);

        parallel_for(kNBand, cpu_threads, [&](int b) {
            std::array<float, 128> proj{};
            std::array<float, 256> kv{};
            const float * lb_b = fuse_lb.data() + static_cast<size_t>(b) * 128u;
            for (int t = 0; t < Fc; ++t) {
                const float * et = e.data() + static_cast<size_t>(t) * 512u;
                matvec_band(fuse_lw, b, 128, et, lb_b, proj.data(), use_simd);
                matvec(fuse_wkv, proj.data(), fuse_bkv.data(), kv.data(), use_simd);
                for (int h = 0; h < 2; ++h) {
                    const size_t k_base = (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * 64u * static_cast<size_t>(Fc);
                    const size_t v_base = (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * static_cast<size_t>(Fc) * 64u
                                        + static_cast<size_t>(t) * 64u;
                    for (int d = 0; d < 64; ++d) {
                        enr.k[k_base + static_cast<size_t>(d) * static_cast<size_t>(Fc) + static_cast<size_t>(t)] =
                            kv[static_cast<size_t>(h * 64 + d)];
                        enr.v[v_base + static_cast<size_t>(d)] =
                            kv[static_cast<size_t>(128 + h * 64 + d)];
                    }
                }
            }
        });

        const auto t1 = std::chrono::steady_clock::now();
        enr.enroll_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return enr;
    }

    // Core causal chunk step matching export_onnx.py::Chunk.forward bit-for-bit!
    std::vector<float> process_stft_chunk(std::span<const float> padded_wav,
                                          const VoxLockEnrollment & enr,
                                          std::vector<float> & h_state,
                                          std::vector<float> & c_state,
                                          VoxLockStats * stats) const {
        if (!loaded || !enr.valid() || padded_wav.size() < static_cast<size_t>(kNFft)) return {};
        const auto t_start = std::chrono::steady_clock::now();

        const size_t need_st = static_cast<size_t>(cfg.num_repeat) * kNBand * static_cast<size_t>(cfg.lstm_hidden);
        if (h_state.size() != need_st) h_state.assign(need_st, 0.0f);
        if (c_state.size() != need_st) c_state.assign(need_st, 0.0f);

        // 1. STFT -> re, im [257, K] (freq-major)
        std::vector<float> re, im;
        int K = 0;
        compute_stft(padded_wav.data(), padded_wav.size(), re, im, K);
        if (K <= 0) return {};
        const auto t_stft = std::chrono::steady_clock::now();

        // 2. TFMap [257, K]
        const int Fe = enr.n_stft_frames;
        std::vector<float> mag(static_cast<size_t>(kNFreq) * static_cast<size_t>(K));
        std::vector<float> tf_feat(static_cast<size_t>(kNFreq) * static_cast<size_t>(K));
        run_for(K, [&](int t) {
            std::array<float, kNFreq> m_col{};
            std::array<float, kNFreq> mn_col{};
            double sq = 0.0;
            for (int f = 0; f < kNFreq; ++f) {
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(K) + static_cast<size_t>(t);
                const float m = std::sqrt(re[idx] * re[idx] + im[idx] * im[idx]);
                mag[idx] = m;
                m_col[static_cast<size_t>(f)] = m;
                sq += static_cast<double>(m) * static_cast<double>(m);
            }
            const float inv_m = 1.0f / static_cast<float>(std::max(std::sqrt(sq), 1e-12));
            for (int f = 0; f < kNFreq; ++f) mn_col[static_cast<size_t>(f)] = m_col[static_cast<size_t>(f)] * inv_m;

            // att = softmax(mix_n[t] @ enroll_n) [Fe]
            std::vector<float> att(static_cast<size_t>(Fe), 0.0f);
            for (int f = 0; f < kNFreq; ++f) {
                const float mf = mn_col[static_cast<size_t>(f)];
                const float * erow = enr.enroll_n.data() + static_cast<size_t>(f) * static_cast<size_t>(Fe);
                for (int e = 0; e < Fe; ++e) att[static_cast<size_t>(e)] += mf * erow[e];
            }
            float amax = -std::numeric_limits<float>::infinity();
            for (float v : att) if (v > amax) amax = v;
            float asum = 0.0f;
            for (float & v : att) { v = std::exp(v - amax); asum += v; }
            const float inv_a = 1.0f / std::max(asum, 1e-12f);
            for (float & v : att) v *= inv_a;

            // tf = enroll_n @ att [257], normalize, then dot(mag, tf) * tf
            std::array<float, kNFreq> tf_col{};
            double tsq = 0.0;
            for (int f = 0; f < kNFreq; ++f) {
                const float * erow = enr.enroll_n.data() + static_cast<size_t>(f) * static_cast<size_t>(Fe);
                const float v = dot_f32_simd(erow, att.data(), Fe, use_simd);
                tf_col[static_cast<size_t>(f)] = v;
                tsq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv_t = 1.0f / static_cast<float>(std::max(std::sqrt(tsq), 1e-12));
            double proj = 0.0;
            for (int f = 0; f < kNFreq; ++f) {
                tf_col[static_cast<size_t>(f)] *= inv_t;
                proj += static_cast<double>(m_col[static_cast<size_t>(f)]) * static_cast<double>(tf_col[static_cast<size_t>(f)]);
            }
            const float pf = static_cast<float>(proj);
            for (int f = 0; f < kNFreq; ++f) {
                tf_feat[static_cast<size_t>(f) * static_cast<size_t>(K) + static_cast<size_t>(t)] =
                    pf * tf_col[static_cast<size_t>(f)];
            }
        });

        // 3. BandSplit + SubbandNorm + CrossFuse -> feat [32, K, 128]
        const int Fc = enr.n_ctx_frames;
        std::vector<float> feat(static_cast<size_t>(kNBand) * static_cast<size_t>(K) * 128u);
        if (use_opt) {
            run_for(kNBand, [&](int b) {
                const int bw   = kBandWidths[static_cast<size_t>(b)];
                const int f0   = band_off[static_cast<size_t>(b)];
                const int c_in = 3 * bw;
                const auto & sw = sub[static_cast<size_t>(b)];
                std::vector<float> raw_x(static_cast<size_t>(c_in));
                std::vector<float> ln_buf(8u * static_cast<size_t>(c_in));
                alignas(64) float q_buf[8][128];
                alignas(64) float a_buf[8][128];
                alignas(64) float g_buf[8][128];
                std::vector<float> scores(static_cast<size_t>(Fc));

                for (int t0 = 0; t0 < K; t0 += 8) {
                    const int M = std::min(8, K - t0);
                    const float * ln_ptrs[8];
                    float * dst_ptrs[8];
                    float * q_ptrs[8];
                    const float * q_in_ptrs[8];
                    const float * a_ptrs[8];
                    float * g_ptrs[8];
                    for (int m = 0; m < M; ++m) {
                        const int t = t0 + m;
                        for (int k = 0; k < bw; ++k) {
                            const size_t idx = static_cast<size_t>(f0 + k) * static_cast<size_t>(K) + static_cast<size_t>(t);
                            raw_x[static_cast<size_t>(k)]          = re[idx];
                            raw_x[static_cast<size_t>(bw + k)]     = im[idx];
                            raw_x[static_cast<size_t>(2 * bw + k)] = tf_feat[idx];
                        }
                        float * lnp = ln_buf.data() + static_cast<size_t>(m) * static_cast<size_t>(c_in);
                        layer_norm_vec(raw_x.data(), lnp, sw.ln_w.data(), sw.ln_b.data(), c_in, cfg.subband_eps);
                        ln_ptrs[m]  = lnp;
                        dst_ptrs[m] = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        q_ptrs[m]   = q_buf[m];
                        q_in_ptrs[m]= dst_ptrs[m];
                        a_ptrs[m]   = a_buf[m];
                        g_ptrs[m]   = g_buf[m];
                    }
                    matmat(sw.proj_w, M, ln_ptrs, sw.proj_b.data(), dst_ptrs, use_simd, false);
                    matmat(fuse_wq, M, q_in_ptrs, fuse_bq.data(), q_ptrs, use_simd, false);
                    for (int m = 0; m < M; ++m) {
                        for (int h = 0; h < 2; ++h) {
                            const float * qh = q_buf[m] + h * 64;
                            const float * kh = enr.k.data() + (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * 64u * static_cast<size_t>(Fc);
                            const float * vh = enr.v.data() + (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * static_cast<size_t>(Fc) * 64u;
                            std::fill(scores.begin(), scores.end(), 0.0f);
                            for (int d = 0; d < 64; ++d) {
                                const float qd = qh[d];
                                const float * krow = kh + static_cast<size_t>(d) * static_cast<size_t>(Fc);
                                for (int e = 0; e < Fc; ++e) scores[static_cast<size_t>(e)] += qd * krow[e];
                            }
                            float smax = -std::numeric_limits<float>::infinity();
                            for (float v : scores) if (v > smax) smax = v;
                            float ssum = 0.0f;
                            for (float & v : scores) { v = std::exp(v - smax); ssum += v; }
                            const float inv_s = 1.0f / std::max(ssum, 1e-12f);
                            for (float & v : scores) v *= inv_s;

                            float * ah = a_buf[m] + h * 64;
                            std::fill_n(ah, 64, 0.0f);
                            for (int e = 0; e < Fc; ++e) {
                                const float w_e = scores[static_cast<size_t>(e)];
                                const float * vrow = vh + static_cast<size_t>(e) * 64u;
                                for (int d = 0; d < 64; ++d) ah[d] += w_e * vrow[d];
                            }
                        }
                    }
                    matmat(fuse_wo, M, a_ptrs, fuse_bo.data(), g_ptrs, use_simd, false);
                    for (int m = 0; m < M; ++m) {
                        for (int d = 0; d < 128; ++d) dst_ptrs[m][d] *= g_buf[m][d];
                    }
                }
            });
        } else {
            parallel_for(kNBand, cpu_threads, [&](int b) {
                const int bw   = kBandWidths[static_cast<size_t>(b)];
                const int f0   = band_off[static_cast<size_t>(b)];
                const int c_in = 3 * bw;
                const auto & sw = sub[static_cast<size_t>(b)];
                std::vector<float> raw_x(static_cast<size_t>(c_in));
                std::vector<float> ln_x(static_cast<size_t>(c_in));
                std::array<float, 128> q_vec{};
                std::array<float, 128> a_vec{};
                std::array<float, 128> g_vec{};
                std::vector<float> scores(static_cast<size_t>(Fc));

                for (int t = 0; t < K; ++t) {
                    for (int k = 0; k < bw; ++k) {
                        const size_t idx = static_cast<size_t>(f0 + k) * static_cast<size_t>(K) + static_cast<size_t>(t);
                        raw_x[static_cast<size_t>(k)]          = re[idx];
                        raw_x[static_cast<size_t>(bw + k)]     = im[idx];
                        raw_x[static_cast<size_t>(2 * bw + k)] = tf_feat[idx];
                    }
                    layer_norm_vec(raw_x.data(), ln_x.data(), sw.ln_w.data(), sw.ln_b.data(), c_in, cfg.subband_eps);
                    float * dst = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                    matvec(sw.proj_w, ln_x.data(), sw.proj_b.data(), dst, use_simd);

                    matvec(fuse_wq, dst, fuse_bq.data(), q_vec.data(), use_simd);
                    for (int h = 0; h < 2; ++h) {
                        const float * qh = q_vec.data() + h * 64;
                        const float * kh = enr.k.data() + (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * 64u * static_cast<size_t>(Fc);
                        const float * vh = enr.v.data() + (static_cast<size_t>(b) * 2u + static_cast<size_t>(h)) * static_cast<size_t>(Fc) * 64u;
                        std::fill(scores.begin(), scores.end(), 0.0f);
                        for (int d = 0; d < 64; ++d) {
                            const float qd = qh[d];
                            const float * krow = kh + static_cast<size_t>(d) * static_cast<size_t>(Fc);
                            for (int e = 0; e < Fc; ++e) scores[static_cast<size_t>(e)] += qd * krow[e];
                        }
                        float smax = -std::numeric_limits<float>::infinity();
                        for (float v : scores) if (v > smax) smax = v;
                        float ssum = 0.0f;
                        for (float & v : scores) { v = std::exp(v - smax); ssum += v; }
                        const float inv_s = 1.0f / std::max(ssum, 1e-12f);
                        for (float & v : scores) v *= inv_s;

                        float * ah = a_vec.data() + h * 64;
                        std::fill_n(ah, 64, 0.0f);
                        for (int e = 0; e < Fc; ++e) {
                            const float w_e = scores[static_cast<size_t>(e)];
                            const float * vrow = vh + static_cast<size_t>(e) * 64u;
                            for (int d = 0; d < 64; ++d) ah[d] += w_e * vrow[d];
                        }
                    }
                    matvec(fuse_wo, a_vec.data(), fuse_bo.data(), g_vec.data(), use_simd);
                    for (int d = 0; d < 128; ++d) dst[d] *= g_vec[static_cast<size_t>(d)];
                }
            });
        }

        // 4. 6-Repeat BSRNN Separator
        constexpr int H = 256;
        for (int j = 0; j < cfg.num_repeat; ++j) {
            const auto & blk = sep[static_cast<size_t>(j)];

            // 4A. band_rnn: causal unidirectional LSTM along time K, independent per band b=0..31!
            if (use_opt) {
                // Batch G bands simultaneously (G=4 on >=8 threads, G=8 on <=4 threads) so trnn_w_ih/hh/proj
                // stay resident in each core's private L2 cache with Gx lower weight bandwidth!
                const int n_groups = (cpu_threads >= 8) ? 8 : 4;
                const int G        = kNBand / n_groups;
                run_for(n_groups, [&](int gi) {
                    const int b0 = gi * G;
                    alignas(64) float xn[8][128];
                    alignas(64) float gates[8][4 * H];
                    const float * xn_ptrs[8];
                    const float * hb_ptrs[8];
                    float * gate_ptrs[8];
                    float * hb_mut[8];
                    float * cb_mut[8];
                    for (int g = 0; g < G; ++g) {
                        const int b = b0 + g;
                        hb_mut[g]    = h_state.data() + (static_cast<size_t>(j) * kNBand + static_cast<size_t>(b)) * H;
                        cb_mut[g]    = c_state.data() + (static_cast<size_t>(j) * kNBand + static_cast<size_t>(b)) * H;
                        hb_ptrs[g]   = hb_mut[g];
                        xn_ptrs[g]   = xn[g];
                        gate_ptrs[g] = gates[g];
                    }
                    for (int t = 0; t < K; ++t) {
                        float * xbt_ptrs[8];
                        for (int g = 0; g < G; ++g) {
                            const int b = b0 + g;
                            xbt_ptrs[g] = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                            layer_norm_vec(xbt_ptrs[g], xn[g], blk.trnn_norm_w.data(), blk.trnn_norm_b.data(), 128, cfg.norm_eps);
                        }
                        matmat(blk.trnn_w_ih, G, xn_ptrs, blk.trnn_b.data(), gate_ptrs, use_simd, false);
                        matmat(blk.trnn_w_hh, G, hb_ptrs, nullptr,           gate_ptrs, use_simd, true);
                        for (int g = 0; g < G; ++g) {
                            lstm_step_fast(gates[g], cb_mut[g], hb_mut[g], H, use_simd);
                        }
                        matmat(blk.trnn_proj_w, G, hb_ptrs, blk.trnn_proj_b.data(), xbt_ptrs, use_simd, true);
                    }
                });
            } else {
                parallel_for(kNBand, cpu_threads, [&](int b) {
                    float * hb = h_state.data() + (static_cast<size_t>(j) * kNBand + static_cast<size_t>(b)) * H;
                    float * cb = c_state.data() + (static_cast<size_t>(j) * kNBand + static_cast<size_t>(b)) * H;
                    std::array<float, 128> xn{};
                    std::array<float, 4 * H> gates{};
                    for (int t = 0; t < K; ++t) {
                        float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        layer_norm_vec(xbt, xn.data(), blk.trnn_norm_w.data(), blk.trnn_norm_b.data(), 128, cfg.norm_eps);
                        matvec(blk.trnn_w_ih, xn.data(), blk.trnn_b.data(), gates.data(), use_simd, /*add=*/false);
                        matvec(blk.trnn_w_hh, hb,        nullptr,           gates.data(), use_simd, /*add=*/true);
                        for (int h = 0; h < H; ++h) {
                            const float ig = sigmoid_f(gates[static_cast<size_t>(h)]);
                            const float fg = sigmoid_f(gates[static_cast<size_t>(H + h)]);
                            const float gg = std::tanh(gates[static_cast<size_t>(2 * H + h)]);
                            const float og = sigmoid_f(gates[static_cast<size_t>(3 * H + h)]);
                            cb[h] = fg * cb[h] + ig * gg;
                            hb[h] = og * std::tanh(cb[h]);
                        }
                        matvec(blk.trnn_proj_w, hb, blk.trnn_proj_b.data(), xbt, use_simd, /*add=*/true);
                    }
                });
            }

            // 4B. band_comm: bidirectional LSTM across the 32 bands, independent per frame t=0..K-1!
            if (use_opt) {
                const int n_tiles = (K + 7) >> 3;
                run_for(n_tiles, [&](int ti) {
                    const int t0 = ti << 3;
                    const int M  = std::min(8, K - t0);
                    // x_gn_b[b][m][128], bi_out_b[b][m][512]
                    std::vector<float> x_gn_buf(static_cast<size_t>(kNBand) * 8u * 128u);
                    std::vector<float> bi_out_buf(static_cast<size_t>(kNBand) * 8u * 2u * H);
                    for (int m = 0; m < M; ++m) {
                        const int t = t0 + m;
                        double sum = 0.0;
                        for (int b = 0; b < kNBand; ++b) {
                            const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                            for (int c = 0; c < 128; ++c) sum += xbt[c];
                        }
                        const float mu = static_cast<float>(sum / static_cast<double>(kNBand * 128));
                        double var = 0.0;
                        for (int b = 0; b < kNBand; ++b) {
                            const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                            for (int c = 0; c < 128; ++c) {
                                const float d = xbt[c] - mu;
                                var += static_cast<double>(d) * static_cast<double>(d);
                            }
                        }
                        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(kNBand * 128)) + cfg.norm_eps);
                        for (int b = 0; b < kNBand; ++b) {
                            const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                            float * dst = x_gn_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 128u;
                            for (int c = 0; c < 128; ++c) {
                                dst[c] = (xbt[c] - mu) * inv * blk.frnn_norm_w[static_cast<size_t>(c)] + blk.frnn_norm_b[static_cast<size_t>(c)];
                            }
                        }
                    }

                    alignas(64) float hf[8][H]{};
                    alignas(64) float cf[8][H]{};
                    alignas(64) float hr[8][H]{};
                    alignas(64) float cr[8][H]{};
                    alignas(64) float gates[8][4 * H];
                    const float * hf_ptrs[8];
                    const float * hr_ptrs[8];
                    float * gate_ptrs[8];
                    for (int m = 0; m < M; ++m) {
                        hf_ptrs[m]   = hf[m];
                        hr_ptrs[m]   = hr[m];
                        gate_ptrs[m] = gates[m];
                    }

                    // Forward b = 0..31 (batched across M frames!)
                    for (int b = 0; b < kNBand; ++b) {
                        const float * x_ptrs[8];
                        for (int m = 0; m < M; ++m) {
                            x_ptrs[m] = x_gn_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 128u;
                        }
                        matmat(blk.frnn_fwd_w_ih, M, x_ptrs, blk.frnn_fwd_b.data(), gate_ptrs, use_simd, false);
                        if (b > 0) {
                            matmat(blk.frnn_fwd_w_hh, M, hf_ptrs, nullptr, gate_ptrs, use_simd, true);
                        }
                        for (int m = 0; m < M; ++m) {
                            lstm_step_fast(gates[m], cf[m], hf[m], H, use_simd);
                            std::memcpy(bi_out_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 2u * H,
                                        hf[m], H * sizeof(float));
                        }
                    }
                    // Reverse b = 31..0 (batched across M frames!)
                    for (int b = kNBand - 1; b >= 0; --b) {
                        const float * x_ptrs[8];
                        for (int m = 0; m < M; ++m) {
                            x_ptrs[m] = x_gn_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 128u;
                        }
                        matmat(blk.frnn_rev_w_ih, M, x_ptrs, blk.frnn_rev_b.data(), gate_ptrs, use_simd, false);
                        if (b < kNBand - 1) {
                            matmat(blk.frnn_rev_w_hh, M, hr_ptrs, nullptr, gate_ptrs, use_simd, true);
                        }
                        for (int m = 0; m < M; ++m) {
                            lstm_step_fast(gates[m], cr[m], hr[m], H, use_simd);
                            std::memcpy(bi_out_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 2u * H + H,
                                        hr[m], H * sizeof(float));
                        }
                    }
                    // Project 512 -> 128 + residual (batched across M frames!)
                    for (int b = 0; b < kNBand; ++b) {
                        const float * bi_ptrs[8];
                        float * xbt_ptrs[8];
                        for (int m = 0; m < M; ++m) {
                            bi_ptrs[m]  = bi_out_buf.data() + (static_cast<size_t>(b) * 8u + static_cast<size_t>(m)) * 2u * H;
                            xbt_ptrs[m] = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t0 + m)) * 128u;
                        }
                        matmat(blk.frnn_proj_w, M, bi_ptrs, blk.frnn_proj_b.data(), xbt_ptrs, use_simd, true);
                    }
                });
            } else {
                parallel_for(K, cpu_threads, [&](int t) {
                    double sum = 0.0;
                    for (int b = 0; b < kNBand; ++b) {
                        const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        for (int c = 0; c < 128; ++c) sum += xbt[c];
                    }
                    const float mu = static_cast<float>(sum / static_cast<double>(kNBand * 128));
                    double var = 0.0;
                    for (int b = 0; b < kNBand; ++b) {
                        const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        for (int c = 0; c < 128; ++c) {
                            const float d = xbt[c] - mu;
                            var += static_cast<double>(d) * static_cast<double>(d);
                        }
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(kNBand * 128)) + cfg.norm_eps);

                    std::array<std::array<float, 128>, kNBand> x_gn{};
                    for (int b = 0; b < kNBand; ++b) {
                        const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        for (int c = 0; c < 128; ++c) {
                            x_gn[static_cast<size_t>(b)][static_cast<size_t>(c)] =
                                (xbt[c] - mu) * inv * blk.frnn_norm_w[static_cast<size_t>(c)] + blk.frnn_norm_b[static_cast<size_t>(c)];
                        }
                    }

                    std::array<std::array<float, 2 * H>, kNBand> bi_out{};
                    std::array<float, H> hf{}, cf{}, hr{}, cr{};
                    std::array<float, 4 * H> gates{};

                    for (int b = 0; b < kNBand; ++b) {
                        matvec(blk.frnn_fwd_w_ih, x_gn[static_cast<size_t>(b)].data(), blk.frnn_fwd_b.data(), gates.data(), use_simd, false);
                        matvec(blk.frnn_fwd_w_hh, hf.data(), nullptr, gates.data(), use_simd, true);
                        for (int h = 0; h < H; ++h) {
                            const float ig = sigmoid_f(gates[static_cast<size_t>(h)]);
                            const float fg = sigmoid_f(gates[static_cast<size_t>(H + h)]);
                            const float gg = std::tanh(gates[static_cast<size_t>(2 * H + h)]);
                            const float og = sigmoid_f(gates[static_cast<size_t>(3 * H + h)]);
                            cf[static_cast<size_t>(h)] = fg * cf[static_cast<size_t>(h)] + ig * gg;
                            hf[static_cast<size_t>(h)] = og * std::tanh(cf[static_cast<size_t>(h)]);
                        }
                        std::memcpy(bi_out[static_cast<size_t>(b)].data(), hf.data(), H * sizeof(float));
                    }
                    for (int b = kNBand - 1; b >= 0; --b) {
                        matvec(blk.frnn_rev_w_ih, x_gn[static_cast<size_t>(b)].data(), blk.frnn_rev_b.data(), gates.data(), use_simd, false);
                        matvec(blk.frnn_rev_w_hh, hr.data(), nullptr, gates.data(), use_simd, true);
                        for (int h = 0; h < H; ++h) {
                            const float ig = sigmoid_f(gates[static_cast<size_t>(h)]);
                            const float fg = sigmoid_f(gates[static_cast<size_t>(H + h)]);
                            const float gg = std::tanh(gates[static_cast<size_t>(2 * H + h)]);
                            const float og = sigmoid_f(gates[static_cast<size_t>(3 * H + h)]);
                            cr[static_cast<size_t>(h)] = fg * cr[static_cast<size_t>(h)] + ig * gg;
                            hr[static_cast<size_t>(h)] = og * std::tanh(cr[static_cast<size_t>(h)]);
                        }
                        std::memcpy(bi_out[static_cast<size_t>(b)].data() + H, hr.data(), H * sizeof(float));
                    }
                    for (int b = 0; b < kNBand; ++b) {
                        float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                        matvec(blk.frnn_proj_w, bi_out[static_cast<size_t>(b)].data(), blk.frnn_proj_b.data(), xbt, use_simd, true);
                    }
                });
            }
        }

        // 5. BandMasker -> complex masked spectrum [257, K]
        std::vector<float> est_re(static_cast<size_t>(kNFreq) * static_cast<size_t>(K));
        std::vector<float> est_im(static_cast<size_t>(kNFreq) * static_cast<size_t>(K));
        if (use_opt) {
            run_for(kNBand, [&](int b) {
                const int bw = kBandWidths[static_cast<size_t>(b)];
                const int f0 = band_off[static_cast<size_t>(b)];
                const float * ln_w = mask_ln_w.data() + static_cast<size_t>(b) * 128u;
                const float * ln_b = mask_ln_b.data() + static_cast<size_t>(b) * 128u;
                const float * c1_b = mask_c1.data() + static_cast<size_t>(b) * 512u;
                const float * c3_b = mask_c3.data() + static_cast<size_t>(b) * 512u;
                const auto & w5    = mask_w5[static_cast<size_t>(b)];
                const auto & c5    = mask_c5[static_cast<size_t>(b)];

                alignas(64) float xn[8][128];
                alignas(64) float y1[8][512];
                alignas(64) float y2[8][512];
                std::vector<float> o_buf(8u * static_cast<size_t>(4 * bw));

                for (int t0 = 0; t0 < K; t0 += 8) {
                    const int M = std::min(8, K - t0);
                    const float * xn_ptrs[8];
                    float * y1_ptrs[8];
                    const float * y1_in[8];
                    float * y2_ptrs[8];
                    const float * y2_in[8];
                    float * o_ptrs[8];
                    for (int m = 0; m < M; ++m) {
                        const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t0 + m)) * 128u;
                        layer_norm_vec(xbt, xn[m], ln_w, ln_b, 128, cfg.subband_eps);
                        xn_ptrs[m] = xn[m];
                        y1_ptrs[m] = y1[m];
                        y1_in[m]   = y1[m];
                        y2_ptrs[m] = y2[m];
                        y2_in[m]   = y2[m];
                        o_ptrs[m]  = o_buf.data() + static_cast<size_t>(m) * static_cast<size_t>(4 * bw);
                    }
                    matmat_band(mask_w1, b, 512, M, xn_ptrs, c1_b, y1_ptrs, use_simd);
                    for (int m = 0; m < M; ++m) tanh_inplace_fast(y1[m], 512, use_simd);
                    matmat_band(mask_w3, b, 512, M, y1_in, c3_b, y2_ptrs, use_simd);
                    for (int m = 0; m < M; ++m) tanh_inplace_fast(y2[m], 512, use_simd);
                    matmat(w5, M, y2_in, c5.data(), o_ptrs, use_simd, false);

                    for (int m = 0; m < M; ++m) {
                        const int t = t0 + m;
                        const float * o = o_ptrs[m];
                        for (int k = 0; k < bw; ++k) {
                            const float mr = o[static_cast<size_t>(0 * 2 * bw + 0 * bw + k)] *
                                             sigmoid_f(o[static_cast<size_t>(1 * 2 * bw + 0 * bw + k)]);
                            const float mi = o[static_cast<size_t>(0 * 2 * bw + 1 * bw + k)] *
                                             sigmoid_f(o[static_cast<size_t>(1 * 2 * bw + 1 * bw + k)]);
                            const size_t idx = static_cast<size_t>(f0 + k) * static_cast<size_t>(K) + static_cast<size_t>(t);
                            const float sr = re[idx];
                            const float si = im[idx];
                            est_re[idx] = sr * mr - si * mi;
                            est_im[idx] = sr * mi + si * mr;
                        }
                    }
                }
            });
        } else {
            parallel_for(kNBand, cpu_threads, [&](int b) {
                const int bw = kBandWidths[static_cast<size_t>(b)];
                const int f0 = band_off[static_cast<size_t>(b)];
                const float * ln_w = mask_ln_w.data() + static_cast<size_t>(b) * 128u;
                const float * ln_b = mask_ln_b.data() + static_cast<size_t>(b) * 128u;
                const float * c1_b = mask_c1.data() + static_cast<size_t>(b) * 512u;
                const float * c3_b = mask_c3.data() + static_cast<size_t>(b) * 512u;
                const auto & w5    = mask_w5[static_cast<size_t>(b)];
                const auto & c5    = mask_c5[static_cast<size_t>(b)];

                std::array<float, 128> xn{};
                std::array<float, 512> y1{};
                std::array<float, 512> y2{};
                std::vector<float> o(static_cast<size_t>(4 * bw));

                for (int t = 0; t < K; ++t) {
                    const float * xbt = feat.data() + (static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(t)) * 128u;
                    layer_norm_vec(xbt, xn.data(), ln_w, ln_b, 128, cfg.subband_eps);
                    matvec_band(mask_w1, b, 512, xn.data(), c1_b, y1.data(), use_simd);
                    for (float & v : y1) v = std::tanh(v);
                    matvec_band(mask_w3, b, 512, y1.data(), c3_b, y2.data(), use_simd);
                    for (float & v : y2) v = std::tanh(v);
                    matvec(w5, y2.data(), c5.data(), o.data(), use_simd);

                    for (int k = 0; k < bw; ++k) {
                        const float mr = o[static_cast<size_t>(0 * 2 * bw + 0 * bw + k)] *
                                         sigmoid_f(o[static_cast<size_t>(1 * 2 * bw + 0 * bw + k)]);
                        const float mi = o[static_cast<size_t>(0 * 2 * bw + 1 * bw + k)] *
                                         sigmoid_f(o[static_cast<size_t>(1 * 2 * bw + 1 * bw + k)]);
                        const size_t idx = static_cast<size_t>(f0 + k) * static_cast<size_t>(K) + static_cast<size_t>(t);
                        const float sr = re[idx];
                        const float si = im[idx];
                        est_re[idx] = sr * mr - si * mi;
                        est_im[idx] = sr * mi + si * mr;
                    }
                }
            });
        }
        const auto t_inf = std::chrono::steady_clock::now();

        // 6. FrameISTFT -> [K, 512] windowed frames
        std::vector<float> frames(static_cast<size_t>(K) * kNFft);
        run_for(K, [&](int t) {
            float cr[kNFreq];
            float ci[kNFreq];
            for (int f = 0; f < kNFreq; ++f) {
                const size_t idx = static_cast<size_t>(f) * static_cast<size_t>(K) + static_cast<size_t>(t);
                cr[f] = est_re[idx];
                ci[f] = est_im[idx];
            }
            float * dst = frames.data() + static_cast<size_t>(t) * kNFft;
            fft.inverse_real(cr, ci, dst);
            for (int i = 0; i < kNFft; ++i) dst[i] *= hann512[static_cast<size_t>(i)];
        });
        const auto t_end = std::chrono::steady_clock::now();

        if (stats) {
            stats->stft_ms  += std::chrono::duration<double, std::milli>(t_stft - t_start).count();
            stats->infer_ms += std::chrono::duration<double, std::milli>(t_inf - t_stft).count();
            stats->istft_ms += std::chrono::duration<double, std::milli>(t_end - t_inf).count();
            stats->n_frames += K;
        }
        return frames;
    }
};

// -----------------------------------------------------------------------------
// VoxLockModel public methods
// -----------------------------------------------------------------------------

VoxLockModel::VoxLockModel() : impl_(std::make_unique<Impl>()) {}
VoxLockModel::~VoxLockModel() = default;
VoxLockModel::VoxLockModel(VoxLockModel &&) noexcept = default;
VoxLockModel & VoxLockModel::operator=(VoxLockModel &&) noexcept = default;

bool VoxLockModel::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const VoxLockConfig & VoxLockModel::config() const noexcept { return impl_->cfg; }
const std::string & VoxLockModel::backend_name() const noexcept { return impl_->bname; }
size_t VoxLockModel::weight_bytes() const noexcept { return impl_ ? impl_->wbytes : 0; }
void VoxLockModel::unload() {
    if (impl_) impl_ = std::make_unique<Impl>();
}

bool VoxLockModel::is_voxlock_gguf(const std::string & gguf_path) {
    gguf_init_params gp{/*no_alloc=*/true, nullptr};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    gguf_free(gctx);
    return arch == "voxlock";
}

bool VoxLockModel::load(const std::string & gguf_path, VoxLockLoadOptions opts, std::string * err) {
    impl_ = std::make_unique<Impl>();
    int n_thr = opts.cpu_threads;
    if (n_thr <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        n_thr = std::clamp(static_cast<int>(hc > 2 ? hc / 2 : 2), 2, 8);
    }
    impl_->cpu_threads = n_thr;
    impl_->use_simd    = opts.use_simd;
    if (const char * ev = std::getenv("GGML_ARIFI_VOXLOCK_SIMD"); ev && ev[0] == '0') {
        impl_->use_simd = false;
    }
    impl_->use_opt = env_flag_on("GGML_ARIFI_VOXLOCK_OPT", true);

    if (!impl_->use_simd) {
        impl_->bname = "CPU-Scalar";
    } else if (voxlock_has_avx512_vnni()) {
        impl_->bname = impl_->use_opt ? "CPU-AVX512-VNNI-P16" : "CPU-AVX512-VNNI";
    } else {
#if defined(__AVX2__)
        impl_->bname = impl_->use_opt ? "CPU-AVX2-P16" : "CPU-AVX2";
#elif defined(__ARM_NEON)
        impl_->bname = "CPU-NEON";
#else
        impl_->bname = "CPU-Scalar";
#endif
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "VoxLockModel: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    try {
        const std::string arch = get_str_kv(gctx, "general.architecture", "");
        if (arch != "voxlock") {
            throw std::runtime_error("unexpected GGUF architecture: " + arch);
        }
        auto & c = impl_->cfg;
        c.quant          = get_str_kv(gctx, "voxlock.quant", "f16");
        c.sample_rate    = static_cast<int>(get_u32_kv(gctx, "voxlock.sample_rate", 16000));
        c.n_fft          = static_cast<int>(get_u32_kv(gctx, "voxlock.n_fft", 512));
        c.hop_length     = static_cast<int>(get_u32_kv(gctx, "voxlock.hop_length", 128));
        c.nband          = static_cast<int>(get_u32_kv(gctx, "voxlock.nband", 32));
        c.feature_dim    = static_cast<int>(get_u32_kv(gctx, "voxlock.feature_dim", 128));
        c.lstm_hidden    = static_cast<int>(get_u32_kv(gctx, "voxlock.lstm_hidden", 256));
        c.num_repeat     = static_cast<int>(get_u32_kv(gctx, "voxlock.num_repeat", 6));
        c.attn_heads     = static_cast<int>(get_u32_kv(gctx, "voxlock.attn_heads", 2));
        c.ecapa_channels = static_cast<int>(get_u32_kv(gctx, "voxlock.ecapa_channels", 512));
        c.ecapa_mels     = static_cast<int>(get_u32_kv(gctx, "voxlock.ecapa_mels", 80));
        c.subband_eps    = get_f32_kv(gctx, "voxlock.subband_eps", std::numeric_limits<float>::epsilon());
        c.norm_eps       = get_f32_kv(gctx, "voxlock.norm_eps", 1e-5f);

        std::ifstream ifs(gguf_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open GGUF stream");
        const size_t data_off = gguf_get_data_offset(gctx);

        auto rf = [&](const std::string & nm) { return read_tensor_f32(ifs, data_off, gctx, meta_ctx, nm); };
        auto rm = [&](const std::string & nm) { return read_weight_mat(ifs, data_off, gctx, meta_ctx, nm, impl_->use_opt); };

        impl_->fbank_mel = rf("fbank.mel");
        impl_->init_windows();

        impl_->ecapa_l1_w    = rf("ecapa.l1.conv.w");
        impl_->ecapa_l1_b    = rf("ecapa.l1.conv.b");
        impl_->ecapa_l1_bn_s = rf("ecapa.l1.bn.s");
        impl_->ecapa_l1_bn_b = rf("ecapa.l1.bn.b");

        for (int bi = 0; bi < 3; ++bi) {
            const std::string op = "ecapa.l" + std::to_string(bi + 2) + ".";
            auto & blk = impl_->ecapa_blocks[static_cast<size_t>(bi)];
            blk.c0_w  = rm(op + "c0.w");
            blk.c0_b  = rf(op + "c0.b");
            blk.bn0_s = rf(op + "bn0.s");
            blk.bn0_b = rf(op + "bn0.b");
            for (int k = 0; k < 7; ++k) {
                const std::string rp = op + "r2." + std::to_string(k) + ".";
                blk.r2[static_cast<size_t>(k)].w  = rf(rp + "w");
                blk.r2[static_cast<size_t>(k)].b  = rf(rp + "b");
                blk.r2[static_cast<size_t>(k)].s  = rf(rp + "s");
                blk.r2[static_cast<size_t>(k)].sh = rf(rp + "sh");
            }
            blk.c2_w  = rm(op + "c2.w");
            blk.c2_b  = rf(op + "c2.b");
            blk.bn2_s = rf(op + "bn2.s");
            blk.bn2_b = rf(op + "bn2.b");
            blk.se_w1 = rf(op + "se.w1");
            blk.se_b1 = rf(op + "se.b1");
            blk.se_w2 = rf(op + "se.w2");
            blk.se_b2 = rf(op + "se.b2");
        }

        impl_->fuse_lw  = rm("fuse.lw");
        impl_->fuse_lb  = rf("fuse.lb");
        impl_->fuse_wq  = rm("fuse.wq");
        impl_->fuse_bq  = rf("fuse.bq");
        impl_->fuse_wkv = rm("fuse.wkv");
        impl_->fuse_bkv = rf("fuse.bkv");
        impl_->fuse_wo  = rm("fuse.wo");
        impl_->fuse_bo  = rf("fuse.bo");

        for (int b = 0; b < kNBand; ++b) {
            const std::string sp = "sub." + std::to_string(b) + ".";
            auto & sw = impl_->sub[static_cast<size_t>(b)];
            sw.ln_w   = rf(sp + "ln.w");
            sw.ln_b   = rf(sp + "ln.b");
            sw.proj_w = rm(sp + "proj.w");
            sw.proj_b = rf(sp + "proj.b");
        }

        for (int j = 0; j < 6; ++j) {
            const std::string op = "sep." + std::to_string(j) + ".";
            auto & sb = impl_->sep[static_cast<size_t>(j)];
            sb.trnn_norm_w   = rf(op + "trnn.norm.w");
            sb.trnn_norm_b   = rf(op + "trnn.norm.b");
            sb.trnn_w_ih     = rm(op + "trnn.w_ih");
            sb.trnn_w_hh     = rm(op + "trnn.w_hh");
            sb.trnn_b        = rf(op + "trnn.b");
            sb.trnn_proj_w   = rm(op + "trnn.proj.w");
            sb.trnn_proj_b   = rf(op + "trnn.proj.b");
            sb.frnn_norm_w   = rf(op + "frnn.norm.w");
            sb.frnn_norm_b   = rf(op + "frnn.norm.b");
            sb.frnn_fwd_w_ih = rm(op + "frnn.fwd.w_ih");
            sb.frnn_fwd_w_hh = rm(op + "frnn.fwd.w_hh");
            sb.frnn_fwd_b    = rf(op + "frnn.fwd.b");
            sb.frnn_rev_w_ih = rm(op + "frnn.rev.w_ih");
            sb.frnn_rev_w_hh = rm(op + "frnn.rev.w_hh");
            sb.frnn_rev_b    = rf(op + "frnn.rev.b");
            sb.frnn_proj_w   = rm(op + "frnn.proj.w");
            sb.frnn_proj_b   = rf(op + "frnn.proj.b");
        }

        impl_->mask_ln_w = rf("mask.ln.w");
        impl_->mask_ln_b = rf("mask.ln.b");
        impl_->mask_w1   = rm("mask.w1");
        impl_->mask_c1   = rf("mask.c1");
        impl_->mask_w3   = rm("mask.w3");
        impl_->mask_c3   = rf("mask.c3");
        for (int b = 0; b < kNBand; ++b) {
            impl_->mask_w5[static_cast<size_t>(b)] = rm("mask." + std::to_string(b) + ".w5");
            impl_->mask_c5[static_cast<size_t>(b)] = rf("mask." + std::to_string(b) + ".c5");
        }

        // Sum approximate active weight memory footprint
        size_t bytes = impl_->ecapa_l1_w.size() * 4 + impl_->fuse_lw.mem_bytes() +
                       impl_->mask_w1.mem_bytes() + impl_->mask_w3.mem_bytes();
        for (const auto & eb : impl_->ecapa_blocks) {
            bytes += eb.c0_w.mem_bytes() + eb.c2_w.mem_bytes();
            for (const auto & r : eb.r2) bytes += r.w.size() * 4;
        }
        for (const auto & sb : impl_->sep) {
            bytes += sb.trnn_w_ih.mem_bytes() + sb.trnn_w_hh.mem_bytes() + sb.trnn_proj_w.mem_bytes() +
                     sb.frnn_fwd_w_ih.mem_bytes() + sb.frnn_fwd_w_hh.mem_bytes() +
                     sb.frnn_rev_w_ih.mem_bytes() + sb.frnn_rev_w_hh.mem_bytes() + sb.frnn_proj_w.mem_bytes();
        }
        for (const auto & m5 : impl_->mask_w5) bytes += m5.mem_bytes();
        impl_->wbytes = bytes;
        impl_->loaded = true;
    } catch (const std::exception & ex) {
        if (err) *err = std::string("VoxLockModel::load failed: ") + ex.what();
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_ = std::make_unique<Impl>();
        return false;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

VoxLockEnrollment VoxLockModel::enroll(std::span<const float> ref_pcm, int sample_rate,
                                       const std::string & speaker_name) const {
    return impl_->enroll(ref_pcm, sample_rate, speaker_name);
}

std::vector<float> VoxLockModel::process_stft_chunk(std::span<const float> padded_wav,
                                                    const VoxLockEnrollment & enrollment,
                                                    std::vector<float> & h_state,
                                                    std::vector<float> & c_state,
                                                    VoxLockStats * stats) const {
    return impl_->process_stft_chunk(padded_wav, enrollment, h_state, c_state, stats);
}

std::vector<float> VoxLockModel::isolate(std::span<const float> mix_pcm,
                                         int sample_rate,
                                         const VoxLockEnrollment & enrollment,
                                         VoxLockStats * stats,
                                         int chunk_frames) const {
    if (!is_loaded() || !enrollment.valid() || mix_pcm.empty()) return {};
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> mix16_buf;
    std::span<const float> mix16 = mix_pcm;
    if (sample_rate != impl_->cfg.sample_rate && sample_rate > 0) {
        mix16_buf = dsp::resample_sinc(mix_pcm, static_cast<uint32_t>(sample_rate),
                                       static_cast<uint32_t>(impl_->cfg.sample_rate));
        mix16 = mix16_buf;
    }

    const size_t N = mix16.size();
    // Reflect-pad by 256 samples on both ends (matches export_onnx.py::stream_reference!)
    std::vector<float> x(N + 512u);
    for (size_t i = 0; i < 256u; ++i) {
        const size_t idx = (N > 1) ? std::min(N - 1, 256u - i) : 0u;
        x[i] = mix16[idx];
    }
    std::memcpy(x.data() + 256u, mix16.data(), N * sizeof(float));
    for (size_t i = 0; i < 256u; ++i) {
        const size_t idx = (N > 1) ? (N > 2 + i ? N - 2 - i : 0u) : 0u;
        x[256u + N + i] = mix16[idx];
    }

    const int nfr = 1 + static_cast<int>((x.size() - static_cast<size_t>(kNFft)) / static_cast<size_t>(kHop));
    const size_t full_len = static_cast<size_t>(nfr - 1) * static_cast<size_t>(kHop) + static_cast<size_t>(kNFft);
    if (x.size() < full_len) x.resize(full_len, 0.0f);

    std::vector<float> out(full_len, 0.0f);
    std::vector<float> env(full_len, 0.0f);
    std::vector<float> h_state, c_state;

    VoxLockStats st_local;
    st_local.audio_s   = static_cast<double>(N) / static_cast<double>(impl_->cfg.sample_rate);
    st_local.enroll_ms = enrollment.enroll_ms;
    st_local.backend   = impl_->bname;

    const int K_step = std::max(1, chunk_frames);
    for (int f0 = 0; f0 < nfr; f0 += K_step) {
        const int kk = std::min(K_step, nfr - f0);
        const size_t seg_off = static_cast<size_t>(f0) * static_cast<size_t>(kHop);
        const size_t seg_len = static_cast<size_t>(kk - 1) * static_cast<size_t>(kHop) + static_cast<size_t>(kNFft);
        auto frames = impl_->process_stft_chunk(
            std::span<const float>(x.data() + seg_off, seg_len),
            enrollment, h_state, c_state, &st_local);
        for (int j = 0; j < kk; ++j) {
            const size_t s = static_cast<size_t>(f0 + j) * static_cast<size_t>(kHop);
            const float * fr = frames.data() + static_cast<size_t>(j) * kNFft;
            for (int i = 0; i < kNFft; ++i) {
                out[s + static_cast<size_t>(i)] += fr[i];
                env[s + static_cast<size_t>(i)] += impl_->hann512_sq[static_cast<size_t>(i)];
            }
        }
    }

    std::vector<float> y16(N);
    for (size_t i = 0; i < N; ++i) {
        const float e = env[256u + i];
        y16[i] = out[256u + i] / (e > 1e-11f ? e : 1.0f);
    }

    std::vector<float> result = (sample_rate != impl_->cfg.sample_rate && sample_rate > 0)
        ? dsp::resample_sinc(y16, static_cast<uint32_t>(impl_->cfg.sample_rate), static_cast<uint32_t>(sample_rate))
        : std::move(y16);

    const auto t1 = std::chrono::steady_clock::now();
    st_local.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats) *stats = st_local;
    return result;
}

// -----------------------------------------------------------------------------
// VoxLockModel::Stream (live causal streaming isolator, 24 ms algorithmic latency)
// -----------------------------------------------------------------------------

struct VoxLockModel::Stream::Impl {
    const VoxLockModel & model;
    VoxLockEnrollment    enr;
    int                  chunk_frames = 3;
    std::vector<float>   in_buf;
    std::vector<float>   ola_buf;
    std::vector<float>   env_buf;
    std::vector<float>   h_state;
    std::vector<float>   c_state;
    bool                 started = false;
    size_t               drop_left = 256u;

    Impl(const VoxLockModel & m, VoxLockEnrollment e, int cf)
        : model(m), enr(std::move(e)), chunk_frames(std::max(1, cf)) {}

    void reset() {
        in_buf.clear();
        ola_buf.clear();
        env_buf.clear();
        h_state.clear();
        c_state.clear();
        started   = false;
        drop_left = 256u;
    }

    std::vector<float> emit_ready(int max_frames) {
        if (max_frames <= 0) return {};
        const size_t seg_len = static_cast<size_t>(max_frames - 1) * kHop + kNFft;
        if (in_buf.size() < seg_len) return {};

        auto frames = model.process_stft_chunk(
            std::span<const float>(in_buf.data(), seg_len), enr, h_state, c_state, nullptr);
        in_buf.erase(in_buf.begin(), in_buf.begin() + static_cast<ptrdiff_t>(max_frames * kHop));

        const size_t need = static_cast<size_t>(max_frames - 1) * kHop + kNFft;
        if (ola_buf.size() < need) {
            ola_buf.resize(need, 0.0f);
            env_buf.resize(need, 0.0f);
        }
        for (int j = 0; j < max_frames; ++j) {
            const size_t s = static_cast<size_t>(j) * kHop;
            const float * fr = frames.data() + static_cast<size_t>(j) * kNFft;
            for (int i = 0; i < kNFft; ++i) {
                ola_buf[s + static_cast<size_t>(i)] += fr[i];
                env_buf[s + static_cast<size_t>(i)] += model.impl_->hann512_sq[static_cast<size_t>(i)];
            }
        }

        const size_t ready_n = static_cast<size_t>(max_frames) * kHop;
        std::vector<float> out;
        out.reserve(ready_n);
        for (size_t i = 0; i < ready_n; ++i) {
            if (drop_left > 0) {
                --drop_left;
            } else {
                const float e = env_buf[i];
                out.push_back(ola_buf[i] / (e > 1e-11f ? e : 1.0f));
            }
        }
        ola_buf.erase(ola_buf.begin(), ola_buf.begin() + static_cast<ptrdiff_t>(ready_n));
        env_buf.erase(env_buf.begin(), env_buf.begin() + static_cast<ptrdiff_t>(ready_n));
        return out;
    }
};

VoxLockModel::Stream::Stream(const VoxLockModel & model, VoxLockEnrollment enrollment, int chunk_frames)
    : impl_(std::make_unique<Impl>(model, std::move(enrollment), chunk_frames)) {}
VoxLockModel::Stream::~Stream() = default;
void VoxLockModel::Stream::reset() { impl_->reset(); }

std::vector<float> VoxLockModel::Stream::feed(std::span<const float> pcm_16k) {
    if (pcm_16k.empty()) return {};
    if (!impl_->started) {
        impl_->started = true;
        impl_->in_buf.insert(impl_->in_buf.end(), 256u, 0.0f);
    }
    impl_->in_buf.insert(impl_->in_buf.end(), pcm_16k.begin(), pcm_16k.end());

    std::vector<float> out;
    const size_t need = static_cast<size_t>(impl_->chunk_frames - 1) * kHop + kNFft;
    while (impl_->in_buf.size() >= need) {
        auto chunk = impl_->emit_ready(impl_->chunk_frames);
        out.insert(out.end(), chunk.begin(), chunk.end());
    }
    return out;
}

std::vector<float> VoxLockModel::Stream::flush() {
    if (!impl_->started) return {};
    impl_->in_buf.insert(impl_->in_buf.end(), 256u + kHop, 0.0f);
    std::vector<float> out;
    while (impl_->in_buf.size() >= static_cast<size_t>(kNFft)) {
        const int avail = 1 + static_cast<int>((impl_->in_buf.size() - kNFft) / kHop);
        auto chunk = impl_->emit_ready(std::min(avail, impl_->chunk_frames));
        out.insert(out.end(), chunk.begin(), chunk.end());
    }
    return out;
}

std::unique_ptr<VoxLockModel::Stream> VoxLockModel::create_stream(VoxLockEnrollment enrollment,
                                                                  int chunk_frames) const {
    return std::make_unique<Stream>(*this, std::move(enrollment), chunk_frames);
}

} // namespace llama_voice
