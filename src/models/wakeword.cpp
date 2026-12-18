#include "llama_voice/wakeword.hpp"
#include "llama_voice/platform.hpp"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float emb_act(float x) noexcept {
    // exact branchless embedding_model.tflite activation: max(-0.4, LeakyReLU(x, 0.2)) = max(-0.4, max(x, 0.2*x))
    const float lrelu = (x > 0.2f * x) ? x : (0.2f * x);
    return (lrelu > -0.4f) ? lrelu : -0.4f;
}

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Precomputed 512-point radix-2 FFT tables (identical to melspectrogram.tflite STFT to 5.6e-8)
struct Fft512Tables {
    std::array<uint16_t, 512> bitrev{};
    std::array<float, 256>    tw_re{};
    std::array<float, 256>    tw_im{};

    Fft512Tables() {
        for (int i = 0; i < 512; ++i) {
            int rev = 0;
            for (int b = 0; b < 9; ++b) {
                rev = (rev << 1) | ((i >> b) & 1);
            }
            bitrev[static_cast<size_t>(i)] = static_cast<uint16_t>(rev);
        }
        for (int k = 0; k < 256; ++k) {
            const double ang = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / 512.0;
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }
};

const Fft512Tables & fft512_tables() {
    static const Fft512Tables kTables;
    return kTables;
}

// Compute 257-bin power spectrum of a real 512-sample windowed frame via in-place radix-2 FFT.
void rfft512_power(const float * x_win, float * power_257) noexcept {
    const auto & tbl = fft512_tables();
    alignas(64) float re[512];
    alignas(64) float im[512];

    for (int i = 0; i < 512; ++i) {
        re[i] = x_win[tbl.bitrev[static_cast<size_t>(i)]];
        im[i] = 0.0f;
    }

    for (int len = 2; len <= 512; len <<= 1) {
        const int half = len >> 1;
        const int step = 512 / len;
        for (int i = 0; i < 512; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tw = j * step;
                const float wr = tbl.tw_re[static_cast<size_t>(tw)];
                const float wi = tbl.tw_im[static_cast<size_t>(tw)];
                const int u = i + j;
                const int v = u + half;
                const float tr = re[v] * wr - im[v] * wi;
                const float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }

    for (int b = 0; b < 257; ++b) {
        power_257[b] = re[b] * re[b] + im[b] * im[b];
    }
}

// Kill-switch for ABBA parity/speed verification: GGML_ARIFI_WAKE_SIMD=0 forces scalar reference path.
bool wake_simd_enabled() noexcept {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_ARIFI_WAKE_SIMD");
        return !(env && std::strcmp(env, "0") == 0);
    }();
    return enabled;
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
bool wake_has_avx512f_vl_fma() noexcept {
    static const bool ok =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma");
    return ok;
}

bool wake_has_avx512_bf16() noexcept {
    static const bool ok =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512bf16");
    return ok;
}

bool wake_bf16_enabled() noexcept {
    static const bool en = []() {
        const char * e = std::getenv("GGML_ARIFI_WAKE_BF16");
        if (e && e[0] == '0') return false;
        const char * ev = std::getenv("GGML_ARIFI_WAKE_VNNI");
        if (ev && ev[0] == '1') return false; // explicit VNNI override
        return wake_simd_enabled() && wake_has_avx512_bf16();
    }();
    return en;
}

bool wake_has_avx512_vnni() noexcept {
    static const bool ok =
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni") &&
        __builtin_cpu_supports("avx512bw");
    return ok;
}

bool wake_vnni_enabled() noexcept {
    static const bool en = []() {
        const char * e = std::getenv("GGML_ARIFI_WAKE_VNNI");
        if (!e || e[0] != '1') return false; // opt-in INT8; hardware BF16 is default for near-bit-exact parity!
        return wake_simd_enabled() && wake_has_avx512_vnni();
    }();
    return en;
}

static inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__attribute__((target("avx512f,avx512vl,avx512bf16"), always_inline))
inline __m512 wake_dpbf16_zmm(__m512 acc, __m512i a_bf16, __m512i b_bf16) noexcept {
    __asm__("vdpbf16ps %2, %1, %0" : "+v"(acc) : "v"(a_bf16), "v"(b_bf16));
    return acc;
}

__attribute__((target("avx512f,avx512vl,avx512bf16"), noinline))
void convert_f32_to_bf16_avx512(const float * __restrict src, size_t N, uint16_t * __restrict dst) noexcept {
    size_t i = 0;
    for (; i + 32 <= N; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        const __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(dst + i), reinterpret_cast<__m512i>(packed));
    }
    for (; i + 16 <= N; i += 16) {
        const __m256bh packed = _mm512_cvtneps_pbh(_mm512_loadu_ps(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), reinterpret_cast<__m256i>(packed));
    }
    for (; i < N; ++i) dst[i] = f32_to_bf16_rne(src[i]);
}

// 32x12 Hardware AVX-512 BF16 Pack16 conv micro-kernel (24 FP32 ZMM accumulators, ZERO GCC spills!)
// 32 BF16 FMAs per vdpbf16ps instruction + full IEEE FP32 exponent range -> 2x speed & near-bit-exact parity!
template <int NSegs>
__attribute__((target("avx512f,avx512vl,avx512bf16"), noinline))
void sgemm_bf16_32x12_avx512(
    const uint32_t * const * a_segs,
    int seg_k2,
    int lda2,
    const uint16_t * __restrict w_blk0,
    const uint16_t * __restrict w_blk1,
    const float * __restrict b_lo,
    const float * __restrict b_hi,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const __m512 vb0  = _mm512_loadu_ps(b_lo);
    const __m512 vb1  = _mm512_loadu_ps(b_hi);
    const __m512 v02  = _mm512_set1_ps(0.2f);
    const __m512 vn04 = _mm512_set1_ps(-0.4f);

#define WAKE_BF16_STORE32(dst, o0, o1) do { \
        __m512 _o0 = (o0), _o1 = (o1); \
        if (apply_emb_act) { \
            _o0 = _mm512_max_ps(vn04, _mm512_max_ps(_o0, _mm512_mul_ps(_o0, v02))); \
            _o1 = _mm512_max_ps(vn04, _mm512_max_ps(_o1, _mm512_mul_ps(_o1, v02))); \
        } \
        _mm512_storeu_ps((dst),      _o0); \
        _mm512_storeu_ps((dst) + 16, _o1); \
    } while (0)

    int m = 0;
    for (; m + 12 <= M; m += 12) {
        __m512 a0 = vb0, b0 = vb1, a1 = vb0, b1 = vb1, a2 = vb0, b2 = vb1, a3 = vb0, b3 = vb1;
        __m512 a4 = vb0, b4 = vb1, a5 = vb0, b5 = vb1, a6 = vb0, b6 = vb1, a7 = vb0, b7 = vb1;
        __m512 a8 = vb0, b8 = vb1, a9 = vb0, b9 = vb1, aa = vb0, ba = vb1, ab = vb0, bb = vb1;
        const uint16_t * pw0 = w_blk0;
        const uint16_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda2;
            const uint32_t * p0  = base + static_cast<size_t>(0)  * lda2;
            const uint32_t * p1  = base + static_cast<size_t>(1)  * lda2;
            const uint32_t * p2  = base + static_cast<size_t>(2)  * lda2;
            const uint32_t * p3  = base + static_cast<size_t>(3)  * lda2;
            const uint32_t * p4  = base + static_cast<size_t>(4)  * lda2;
            const uint32_t * p5  = base + static_cast<size_t>(5)  * lda2;
            const uint32_t * p6  = base + static_cast<size_t>(6)  * lda2;
            const uint32_t * p7  = base + static_cast<size_t>(7)  * lda2;
            const uint32_t * p8  = base + static_cast<size_t>(8)  * lda2;
            const uint32_t * p9  = base + static_cast<size_t>(9)  * lda2;
            const uint32_t * p10 = base + static_cast<size_t>(10) * lda2;
            const uint32_t * p11 = base + static_cast<size_t>(11) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 32; pw1 += 32;
                __m512i v;
                v = _mm512_set1_epi32(static_cast<int32_t>(p0[k]));  a0 = wake_dpbf16_zmm(a0, v, w0); b0 = wake_dpbf16_zmm(b0, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p1[k]));  a1 = wake_dpbf16_zmm(a1, v, w0); b1 = wake_dpbf16_zmm(b1, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p2[k]));  a2 = wake_dpbf16_zmm(a2, v, w0); b2 = wake_dpbf16_zmm(b2, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p3[k]));  a3 = wake_dpbf16_zmm(a3, v, w0); b3 = wake_dpbf16_zmm(b3, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p4[k]));  a4 = wake_dpbf16_zmm(a4, v, w0); b4 = wake_dpbf16_zmm(b4, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p5[k]));  a5 = wake_dpbf16_zmm(a5, v, w0); b5 = wake_dpbf16_zmm(b5, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p6[k]));  a6 = wake_dpbf16_zmm(a6, v, w0); b6 = wake_dpbf16_zmm(b6, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p7[k]));  a7 = wake_dpbf16_zmm(a7, v, w0); b7 = wake_dpbf16_zmm(b7, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p8[k]));  a8 = wake_dpbf16_zmm(a8, v, w0); b8 = wake_dpbf16_zmm(b8, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p9[k]));  a9 = wake_dpbf16_zmm(a9, v, w0); b9 = wake_dpbf16_zmm(b9, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p10[k])); aa = wake_dpbf16_zmm(aa, v, w0); ba = wake_dpbf16_zmm(ba, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p11[k])); ab = wake_dpbf16_zmm(ab, v, w0); bb = wake_dpbf16_zmm(bb, v, w1);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_BF16_STORE32(cd + static_cast<size_t>(0)  * ldc, a0, b0);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(1)  * ldc, a1, b1);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(2)  * ldc, a2, b2);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(3)  * ldc, a3, b3);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(4)  * ldc, a4, b4);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(5)  * ldc, a5, b5);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(6)  * ldc, a6, b6);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(7)  * ldc, a7, b7);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(8)  * ldc, a8, b8);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(9)  * ldc, a9, b9);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(10) * ldc, aa, ba);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(11) * ldc, ab, bb);
    }
    for (; m + 4 <= M; m += 4) {
        __m512 a0 = vb0, b0 = vb1, a1 = vb0, b1 = vb1, a2 = vb0, b2 = vb1, a3 = vb0, b3 = vb1;
        const uint16_t * pw0 = w_blk0;
        const uint16_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda2;
            const uint32_t * p0 = base + static_cast<size_t>(0) * lda2;
            const uint32_t * p1 = base + static_cast<size_t>(1) * lda2;
            const uint32_t * p2 = base + static_cast<size_t>(2) * lda2;
            const uint32_t * p3 = base + static_cast<size_t>(3) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 32; pw1 += 32;
                __m512i v;
                v = _mm512_set1_epi32(static_cast<int32_t>(p0[k])); a0 = wake_dpbf16_zmm(a0, v, w0); b0 = wake_dpbf16_zmm(b0, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p1[k])); a1 = wake_dpbf16_zmm(a1, v, w0); b1 = wake_dpbf16_zmm(b1, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p2[k])); a2 = wake_dpbf16_zmm(a2, v, w0); b2 = wake_dpbf16_zmm(b2, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p3[k])); a3 = wake_dpbf16_zmm(a3, v, w0); b3 = wake_dpbf16_zmm(b3, v, w1);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_BF16_STORE32(cd + static_cast<size_t>(0) * ldc, a0, b0);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(1) * ldc, a1, b1);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(2) * ldc, a2, b2);
        WAKE_BF16_STORE32(cd + static_cast<size_t>(3) * ldc, a3, b3);
    }
    for (; m < M; ++m) {
        __m512 a0 = vb0, b0 = vb1;
        const uint16_t * pw0 = w_blk0;
        const uint16_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * p0 = a_segs[s] + static_cast<size_t>(m) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 32; pw1 += 32;
                const __m512i v = _mm512_set1_epi32(static_cast<int32_t>(p0[k]));
                a0 = wake_dpbf16_zmm(a0, v, w0); b0 = wake_dpbf16_zmm(b0, v, w1);
            }
        }
        WAKE_BF16_STORE32(C + static_cast<size_t>(m) * ldc, a0, b0);
    }
#undef WAKE_BF16_STORE32
}

template <int NSegs>
__attribute__((target("avx512f,avx512vl,avx512bf16"), noinline))
void sgemm_bf16_16x16_avx512(
    const uint32_t * const * a_segs,
    int seg_k2,
    int lda2,
    const uint16_t * __restrict w_blk0,
    const float * __restrict b_lo,
    float * __restrict C,
    int ldc,
    int M,
    __mmask16 store_mask,
    bool apply_emb_act) noexcept {

    const __m512 vb0  = _mm512_maskz_loadu_ps(store_mask, b_lo);
    const __m512 v02  = _mm512_set1_ps(0.2f);
    const __m512 vn04 = _mm512_set1_ps(-0.4f);

#define WAKE_BF16_STORE16(dst, o0) do { \
        __m512 _o0 = (o0); \
        if (apply_emb_act) { \
            _o0 = _mm512_max_ps(vn04, _mm512_max_ps(_o0, _mm512_mul_ps(_o0, v02))); \
        } \
        _mm512_mask_storeu_ps((dst), store_mask, _o0); \
    } while (0)

    int m = 0;
    for (; m + 16 <= M; m += 16) {
        __m512 a0 = vb0, a1 = vb0, a2 = vb0, a3 = vb0, a4 = vb0, a5 = vb0, a6 = vb0, a7 = vb0;
        __m512 a8 = vb0, a9 = vb0, a10 = vb0, a11 = vb0, a12 = vb0, a13 = vb0, a14 = vb0, a15 = vb0;
        const uint16_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda2;
            const uint32_t * p0  = base + static_cast<size_t>(0)  * lda2;
            const uint32_t * p1  = base + static_cast<size_t>(1)  * lda2;
            const uint32_t * p2  = base + static_cast<size_t>(2)  * lda2;
            const uint32_t * p3  = base + static_cast<size_t>(3)  * lda2;
            const uint32_t * p4  = base + static_cast<size_t>(4)  * lda2;
            const uint32_t * p5  = base + static_cast<size_t>(5)  * lda2;
            const uint32_t * p6  = base + static_cast<size_t>(6)  * lda2;
            const uint32_t * p7  = base + static_cast<size_t>(7)  * lda2;
            const uint32_t * p8  = base + static_cast<size_t>(8)  * lda2;
            const uint32_t * p9  = base + static_cast<size_t>(9)  * lda2;
            const uint32_t * p10 = base + static_cast<size_t>(10) * lda2;
            const uint32_t * p11 = base + static_cast<size_t>(11) * lda2;
            const uint32_t * p12 = base + static_cast<size_t>(12) * lda2;
            const uint32_t * p13 = base + static_cast<size_t>(13) * lda2;
            const uint32_t * p14 = base + static_cast<size_t>(14) * lda2;
            const uint32_t * p15 = base + static_cast<size_t>(15) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 32;
                a0  = wake_dpbf16_zmm(a0,  _mm512_set1_epi32(static_cast<int32_t>(p0[k])),  w0);
                a1  = wake_dpbf16_zmm(a1,  _mm512_set1_epi32(static_cast<int32_t>(p1[k])),  w0);
                a2  = wake_dpbf16_zmm(a2,  _mm512_set1_epi32(static_cast<int32_t>(p2[k])),  w0);
                a3  = wake_dpbf16_zmm(a3,  _mm512_set1_epi32(static_cast<int32_t>(p3[k])),  w0);
                a4  = wake_dpbf16_zmm(a4,  _mm512_set1_epi32(static_cast<int32_t>(p4[k])),  w0);
                a5  = wake_dpbf16_zmm(a5,  _mm512_set1_epi32(static_cast<int32_t>(p5[k])),  w0);
                a6  = wake_dpbf16_zmm(a6,  _mm512_set1_epi32(static_cast<int32_t>(p6[k])),  w0);
                a7  = wake_dpbf16_zmm(a7,  _mm512_set1_epi32(static_cast<int32_t>(p7[k])),  w0);
                a8  = wake_dpbf16_zmm(a8,  _mm512_set1_epi32(static_cast<int32_t>(p8[k])),  w0);
                a9  = wake_dpbf16_zmm(a9,  _mm512_set1_epi32(static_cast<int32_t>(p9[k])),  w0);
                a10 = wake_dpbf16_zmm(a10, _mm512_set1_epi32(static_cast<int32_t>(p10[k])), w0);
                a11 = wake_dpbf16_zmm(a11, _mm512_set1_epi32(static_cast<int32_t>(p11[k])), w0);
                a12 = wake_dpbf16_zmm(a12, _mm512_set1_epi32(static_cast<int32_t>(p12[k])), w0);
                a13 = wake_dpbf16_zmm(a13, _mm512_set1_epi32(static_cast<int32_t>(p13[k])), w0);
                a14 = wake_dpbf16_zmm(a14, _mm512_set1_epi32(static_cast<int32_t>(p14[k])), w0);
                a15 = wake_dpbf16_zmm(a15, _mm512_set1_epi32(static_cast<int32_t>(p15[k])), w0);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_BF16_STORE16(cd + static_cast<size_t>(0)  * ldc, a0);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(1)  * ldc, a1);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(2)  * ldc, a2);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(3)  * ldc, a3);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(4)  * ldc, a4);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(5)  * ldc, a5);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(6)  * ldc, a6);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(7)  * ldc, a7);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(8)  * ldc, a8);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(9)  * ldc, a9);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(10) * ldc, a10);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(11) * ldc, a11);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(12) * ldc, a12);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(13) * ldc, a13);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(14) * ldc, a14);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(15) * ldc, a15);
    }
    for (; m + 4 <= M; m += 4) {
        __m512 a0 = vb0, a1 = vb0, a2 = vb0, a3 = vb0;
        const uint16_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda2;
            const uint32_t * p0 = base + static_cast<size_t>(0) * lda2;
            const uint32_t * p1 = base + static_cast<size_t>(1) * lda2;
            const uint32_t * p2 = base + static_cast<size_t>(2) * lda2;
            const uint32_t * p3 = base + static_cast<size_t>(3) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 32;
                a0 = wake_dpbf16_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(p0[k])), w0);
                a1 = wake_dpbf16_zmm(a1, _mm512_set1_epi32(static_cast<int32_t>(p1[k])), w0);
                a2 = wake_dpbf16_zmm(a2, _mm512_set1_epi32(static_cast<int32_t>(p2[k])), w0);
                a3 = wake_dpbf16_zmm(a3, _mm512_set1_epi32(static_cast<int32_t>(p3[k])), w0);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_BF16_STORE16(cd + static_cast<size_t>(0) * ldc, a0);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(1) * ldc, a1);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(2) * ldc, a2);
        WAKE_BF16_STORE16(cd + static_cast<size_t>(3) * ldc, a3);
    }
    for (; m < M; ++m) {
        __m512 a0 = vb0;
        const uint16_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * p0 = a_segs[s] + static_cast<size_t>(m) * lda2;
            for (int k = 0; k < seg_k2; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 32;
                a0 = wake_dpbf16_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(p0[k])), w0);
            }
        }
        WAKE_BF16_STORE16(C + static_cast<size_t>(m) * ldc, a0);
    }
#undef WAKE_BF16_STORE16
}

void conv2d_nhwc_bf16_avx512(
    const float * in, int H, int W, int Cin,
    const uint16_t * w_bf16_p16, const float * bias,
    int Cout, int Kh, int Kw,
    bool pad_same, bool apply_emb_act,
    uint16_t * bf_in, uint16_t * bf_pad,
    float * out, int & out_H, int & out_W) noexcept {

    out_H = pad_same ? H : (H - Kh + 1);
    out_W = pad_same ? W : (W - Kw + 1);
    const int K   = Kh * Kw * Cin;
    const int K2  = K >> 1;
    const int M   = out_H * out_W;
    const int n_blk16 = (Cout + 15) >> 4;
    const size_t blk_u16 = static_cast<size_t>(K2) * 32u;

    convert_f32_to_bf16_avx512(in, static_cast<size_t>(H) * W * Cin, bf_in);

    if (Kh == 3 && Kw == 1 && !pad_same) {
        const int cin2 = Cin >> 1;
        const uint32_t * u32 = reinterpret_cast<const uint32_t *>(bf_in);
        const uint32_t * segs[3] = {
            u32,
            u32 + static_cast<size_t>(W) * cin2,
            u32 + static_cast<size_t>(2 * W) * cin2
        };
        int b = 0;
        for (; b + 2 <= n_blk16 && (b + 2) * 16 <= Cout; b += 2) {
            const int n0 = b * 16;
            sgemm_bf16_32x12_avx512<3>(
                segs, cin2, cin2,
                w_bf16_p16 + static_cast<size_t>(b) * blk_u16,
                w_bf16_p16 + static_cast<size_t>(b + 1) * blk_u16,
                bias + n0, bias + n0 + 16,
                out + n0, Cout, M, apply_emb_act);
        }
        for (; b < n_blk16; ++b) {
            const int n0 = b * 16;
            const int rem = std::min(16, Cout - n0);
            const __mmask16 mask = (rem == 16) ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rem) - 1u);
            sgemm_bf16_16x16_avx512<3>(
                segs, cin2, cin2,
                w_bf16_p16 + static_cast<size_t>(b) * blk_u16,
                bias + n0, out + n0, Cout, M, mask, apply_emb_act);
        }
        return;
    }

    // Kh == 1 && Kw == 3 && pad_same: row-pad quantized bf16 buffer with exact 0x0000 (2x smaller than FP32!)
    const int row_u16 = W * Cin;
    const int pad_stride_u16 = (W + 2) * Cin;
    const int pad_stride2 = pad_stride_u16 >> 1;
    const int cin2 = Cin >> 1;
    for (int y = 0; y < H; ++y) {
        uint16_t * dst = bf_pad + static_cast<size_t>(y) * pad_stride_u16;
        std::memset(dst, 0, static_cast<size_t>(Cin) * sizeof(uint16_t));
        std::memcpy(dst + Cin, bf_in + static_cast<size_t>(y) * row_u16, static_cast<size_t>(row_u16) * sizeof(uint16_t));
        std::memset(dst + static_cast<size_t>(W + 1) * Cin, 0, static_cast<size_t>(Cin) * sizeof(uint16_t));
    }
    const uint32_t * u32_pad = reinterpret_cast<const uint32_t *>(bf_pad);
    int b = 0;
    for (; b + 2 <= n_blk16 && (b + 2) * 16 <= Cout; b += 2) {
        const int n0 = b * 16;
        const uint16_t * wb0 = w_bf16_p16 + static_cast<size_t>(b) * blk_u16;
        const uint16_t * wb1 = w_bf16_p16 + static_cast<size_t>(b + 1) * blk_u16;
        for (int y = 0; y < H; ++y) {
            const uint32_t * seg0 = u32_pad + static_cast<size_t>(y) * pad_stride2;
            sgemm_bf16_32x12_avx512<1>(
                &seg0, K2, cin2, wb0, wb1,
                bias + n0, bias + n0 + 16,
                out + static_cast<size_t>(y * W) * Cout + n0, Cout, W, apply_emb_act);
        }
    }
    for (; b < n_blk16; ++b) {
        const int n0 = b * 16;
        const int rem = std::min(16, Cout - n0);
        const __mmask16 mask = (rem == 16) ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rem) - 1u);
        const uint16_t * wb0 = w_bf16_p16 + static_cast<size_t>(b) * blk_u16;
        for (int y = 0; y < H; ++y) {
            const uint32_t * seg0 = u32_pad + static_cast<size_t>(y) * pad_stride2;
            sgemm_bf16_16x16_avx512<1>(
                &seg0, K2, cin2, wb0,
                bias + n0, out + static_cast<size_t>(y * W) * Cout + n0, Cout, W, mask, apply_emb_act);
        }
    }
}

__attribute__((target("avx512f,avx512vl,avx512vnni,avx512bw"), always_inline))
inline __m512i wake_dpbusd_zmm(__m512i acc, __m512i u8_a, __m512i s8_b) noexcept {
    __asm__("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(u8_a), "v"(s8_b));
    return acc;
}

// Quantize float32 activation tensor [0..N-1] to exact zero-snapped uint8_t [0..255] in one AVX-512 pass.
// Guarantees 0.0f maps exactly to `u_zero` so zero-padding introduces zero zero-point drift!
__attribute__((target("avx512f,avx512vl,avx512vnni,avx512bw"), noinline))
void quantize_layer_u8_avx512(
    const float * __restrict src,
    size_t N,
    uint8_t * __restrict dst,
    float & out_scale,
    float & out_amin_exact,
    uint8_t & out_uzero) noexcept {

    __m512 vmin = _mm512_setzero_ps();
    __m512 vmax = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= N; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        vmin = _mm512_min_ps(vmin, v);
        vmax = _mm512_max_ps(vmax, v);
    }
    float amin = _mm512_reduce_min_ps(vmin);
    float amax = _mm512_reduce_max_ps(vmax);
    for (; i < N; ++i) {
        if (src[i] < amin) amin = src[i];
        if (src[i] > amax) amax = src[i];
    }
    const float span = amax - amin;
    if (span < 1e-7f) {
        out_scale      = 1.0f;
        out_amin_exact = 0.0f;
        out_uzero      = 0;
        std::memset(dst, 0, N);
        return;
    }
    const float raw_s = span * (1.0f / 255.0f);
    int uz = static_cast<int>(std::lrintf(-amin / raw_s));
    if (uz < 0) uz = 0;
    if (uz > 255) uz = 255;
    float s_lo = (uz > 0)   ? (-amin / static_cast<float>(uz))        : 0.0f;
    float s_hi = (uz < 255) ? (amax  / static_cast<float>(255 - uz))  : 0.0f;
    const float s = std::max({s_lo, s_hi, 1e-8f});
    const float inv_s = 1.0f / s;
    const float amin_ex = -static_cast<float>(uz) * s;
    out_scale      = s;
    out_amin_exact = amin_ex;
    out_uzero      = static_cast<uint8_t>(uz);

    const __m512 vinv = _mm512_set1_ps(inv_s);
    const __m512 vuz  = _mm512_set1_ps(static_cast<float>(uz));
    const __m512 v0   = _mm512_setzero_ps();
    const __m512 v255 = _mm512_set1_ps(255.0f);
    i = 0;
    for (; i + 16 <= N; i += 16) {
        const __m512 qf = _mm512_min_ps(v255, _mm512_max_ps(v0, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), vinv, vuz)));
        const __m512i qi = _mm512_cvtps_epi32(qf);
        const __m128i qb = _mm512_cvtusepi32_epi8(qi);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), qb);
    }
    for (; i < N; ++i) {
        int q = static_cast<int>(std::lrintf(src[i] * inv_s + static_cast<float>(uz)));
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        dst[i] = static_cast<uint8_t>(q);
    }
}

// 32x12 Broadcast-VNNI512 Pack16 conv micro-kernel (24 ZMM accumulators, ZERO GCC spills via vpdpbusd asm!).
// Processes 32 output channels (2x16 Pack16 blocks) x 12 pixels per iteration: 1,536 INT8 MACs per 24 instructions!
template <int NSegs>
__attribute__((target("avx512f,avx512vl,avx512vnni,avx512bw"), noinline))
void sgemm_vnni_32x12_avx512(
    const uint32_t * const * a_segs,
    int seg_k4,
    int lda4,
    const int8_t * __restrict w_blk0,
    const int8_t * __restrict w_blk1,
    const float * __restrict sc0,
    const float * __restrict sc1,
    const float * __restrict eb0,
    const float * __restrict eb1,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const __m512 vsc0 = _mm512_loadu_ps(sc0), vsc1 = _mm512_loadu_ps(sc1);
    const __m512 veb0 = _mm512_loadu_ps(eb0), veb1 = _mm512_loadu_ps(eb1);
    const __m512 v02  = _mm512_set1_ps(0.2f);
    const __m512 vn04 = _mm512_set1_ps(-0.4f);

#define WAKE_VNNI_STORE32(dst, ia0, ia1) do { \
        __m512 _o0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), vsc0, veb0); \
        __m512 _o1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), vsc1, veb1); \
        if (apply_emb_act) { \
            _o0 = _mm512_max_ps(vn04, _mm512_max_ps(_o0, _mm512_mul_ps(_o0, v02))); \
            _o1 = _mm512_max_ps(vn04, _mm512_max_ps(_o1, _mm512_mul_ps(_o1, v02))); \
        } \
        _mm512_storeu_ps((dst),      _o0); \
        _mm512_storeu_ps((dst) + 16, _o1); \
    } while (0)

    int m = 0;
    for (; m + 12 <= M; m += 12) {
        __m512i a0 = _mm512_setzero_si512(), b0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), b2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512(), b3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), b4 = _mm512_setzero_si512();
        __m512i a5 = _mm512_setzero_si512(), b5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), b6 = _mm512_setzero_si512();
        __m512i a7 = _mm512_setzero_si512(), b7 = _mm512_setzero_si512();
        __m512i a8 = _mm512_setzero_si512(), b8 = _mm512_setzero_si512();
        __m512i a9 = _mm512_setzero_si512(), b9 = _mm512_setzero_si512();
        __m512i aa = _mm512_setzero_si512(), ba = _mm512_setzero_si512();
        __m512i ab = _mm512_setzero_si512(), bb = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        const int8_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda4;
            const uint32_t * p0  = base + static_cast<size_t>(0)  * lda4;
            const uint32_t * p1  = base + static_cast<size_t>(1)  * lda4;
            const uint32_t * p2  = base + static_cast<size_t>(2)  * lda4;
            const uint32_t * p3  = base + static_cast<size_t>(3)  * lda4;
            const uint32_t * p4  = base + static_cast<size_t>(4)  * lda4;
            const uint32_t * p5  = base + static_cast<size_t>(5)  * lda4;
            const uint32_t * p6  = base + static_cast<size_t>(6)  * lda4;
            const uint32_t * p7  = base + static_cast<size_t>(7)  * lda4;
            const uint32_t * p8  = base + static_cast<size_t>(8)  * lda4;
            const uint32_t * p9  = base + static_cast<size_t>(9)  * lda4;
            const uint32_t * p10 = base + static_cast<size_t>(10) * lda4;
            const uint32_t * p11 = base + static_cast<size_t>(11) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 64; pw1 += 64;
                __m512i v;
                v = _mm512_set1_epi32(static_cast<int32_t>(p0[k]));  a0 = wake_dpbusd_zmm(a0, v, w0); b0 = wake_dpbusd_zmm(b0, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p1[k]));  a1 = wake_dpbusd_zmm(a1, v, w0); b1 = wake_dpbusd_zmm(b1, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p2[k]));  a2 = wake_dpbusd_zmm(a2, v, w0); b2 = wake_dpbusd_zmm(b2, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p3[k]));  a3 = wake_dpbusd_zmm(a3, v, w0); b3 = wake_dpbusd_zmm(b3, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p4[k]));  a4 = wake_dpbusd_zmm(a4, v, w0); b4 = wake_dpbusd_zmm(b4, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p5[k]));  a5 = wake_dpbusd_zmm(a5, v, w0); b5 = wake_dpbusd_zmm(b5, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p6[k]));  a6 = wake_dpbusd_zmm(a6, v, w0); b6 = wake_dpbusd_zmm(b6, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p7[k]));  a7 = wake_dpbusd_zmm(a7, v, w0); b7 = wake_dpbusd_zmm(b7, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p8[k]));  a8 = wake_dpbusd_zmm(a8, v, w0); b8 = wake_dpbusd_zmm(b8, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p9[k]));  a9 = wake_dpbusd_zmm(a9, v, w0); b9 = wake_dpbusd_zmm(b9, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p10[k])); aa = wake_dpbusd_zmm(aa, v, w0); ba = wake_dpbusd_zmm(ba, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p11[k])); ab = wake_dpbusd_zmm(ab, v, w0); bb = wake_dpbusd_zmm(bb, v, w1);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(0)  * ldc, a0, b0);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(1)  * ldc, a1, b1);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(2)  * ldc, a2, b2);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(3)  * ldc, a3, b3);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(4)  * ldc, a4, b4);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(5)  * ldc, a5, b5);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(6)  * ldc, a6, b6);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(7)  * ldc, a7, b7);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(8)  * ldc, a8, b8);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(9)  * ldc, a9, b9);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(10) * ldc, aa, ba);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(11) * ldc, ab, bb);
    }
    for (; m + 4 <= M; m += 4) {
        __m512i a0 = _mm512_setzero_si512(), b0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), b2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512(), b3 = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        const int8_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda4;
            const uint32_t * p0 = base + static_cast<size_t>(0) * lda4;
            const uint32_t * p1 = base + static_cast<size_t>(1) * lda4;
            const uint32_t * p2 = base + static_cast<size_t>(2) * lda4;
            const uint32_t * p3 = base + static_cast<size_t>(3) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 64; pw1 += 64;
                __m512i v;
                v = _mm512_set1_epi32(static_cast<int32_t>(p0[k])); a0 = wake_dpbusd_zmm(a0, v, w0); b0 = wake_dpbusd_zmm(b0, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p1[k])); a1 = wake_dpbusd_zmm(a1, v, w0); b1 = wake_dpbusd_zmm(b1, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p2[k])); a2 = wake_dpbusd_zmm(a2, v, w0); b2 = wake_dpbusd_zmm(b2, v, w1);
                v = _mm512_set1_epi32(static_cast<int32_t>(p3[k])); a3 = wake_dpbusd_zmm(a3, v, w0); b3 = wake_dpbusd_zmm(b3, v, w1);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(0) * ldc, a0, b0);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(1) * ldc, a1, b1);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(2) * ldc, a2, b2);
        WAKE_VNNI_STORE32(cd + static_cast<size_t>(3) * ldc, a3, b3);
    }
    for (; m < M; ++m) {
        __m512i a0 = _mm512_setzero_si512(), b0 = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        const int8_t * pw1 = w_blk1;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * p0 = a_segs[s] + static_cast<size_t>(m) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw1));
                pw0 += 64; pw1 += 64;
                const __m512i v = _mm512_set1_epi32(static_cast<int32_t>(p0[k]));
                a0 = wake_dpbusd_zmm(a0, v, w0); b0 = wake_dpbusd_zmm(b0, v, w1);
            }
        }
        WAKE_VNNI_STORE32(C + static_cast<size_t>(m) * ldc, a0, b0);
    }
#undef WAKE_VNNI_STORE32
}

// 16x16 (or masked 8x16) Broadcast-VNNI512 Pack16 conv micro-kernel (handles rem=16 for Cout=48 and rem=8 for Cout=24/72!).
template <int NSegs>
__attribute__((target("avx512f,avx512vl,avx512vnni,avx512bw"), noinline))
void sgemm_vnni_16x16_avx512(
    const uint32_t * const * a_segs,
    int seg_k4,
    int lda4,
    const int8_t * __restrict w_blk0,
    const float * __restrict sc0,
    const float * __restrict eb0,
    float * __restrict C,
    int ldc,
    int M,
    __mmask16 store_mask,
    bool apply_emb_act) noexcept {

    const __m512 vsc0 = _mm512_loadu_ps(sc0);
    const __m512 veb0 = _mm512_loadu_ps(eb0);
    const __m512 v02  = _mm512_set1_ps(0.2f);
    const __m512 vn04 = _mm512_set1_ps(-0.4f);

#define WAKE_VNNI_STORE16(dst, ia0) do { \
        __m512 _o0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), vsc0, veb0); \
        if (apply_emb_act) { \
            _o0 = _mm512_max_ps(vn04, _mm512_max_ps(_o0, _mm512_mul_ps(_o0, v02))); \
        } \
        _mm512_mask_storeu_ps((dst), store_mask, _o0); \
    } while (0)

    int m = 0;
    for (; m + 16 <= M; m += 16) {
        __m512i a0  = _mm512_setzero_si512(), a1  = _mm512_setzero_si512();
        __m512i a2  = _mm512_setzero_si512(), a3  = _mm512_setzero_si512();
        __m512i a4  = _mm512_setzero_si512(), a5  = _mm512_setzero_si512();
        __m512i a6  = _mm512_setzero_si512(), a7  = _mm512_setzero_si512();
        __m512i a8  = _mm512_setzero_si512(), a9  = _mm512_setzero_si512();
        __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
        __m512i a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
        __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda4;
            const uint32_t * p0  = base + static_cast<size_t>(0)  * lda4;
            const uint32_t * p1  = base + static_cast<size_t>(1)  * lda4;
            const uint32_t * p2  = base + static_cast<size_t>(2)  * lda4;
            const uint32_t * p3  = base + static_cast<size_t>(3)  * lda4;
            const uint32_t * p4  = base + static_cast<size_t>(4)  * lda4;
            const uint32_t * p5  = base + static_cast<size_t>(5)  * lda4;
            const uint32_t * p6  = base + static_cast<size_t>(6)  * lda4;
            const uint32_t * p7  = base + static_cast<size_t>(7)  * lda4;
            const uint32_t * p8  = base + static_cast<size_t>(8)  * lda4;
            const uint32_t * p9  = base + static_cast<size_t>(9)  * lda4;
            const uint32_t * p10 = base + static_cast<size_t>(10) * lda4;
            const uint32_t * p11 = base + static_cast<size_t>(11) * lda4;
            const uint32_t * p12 = base + static_cast<size_t>(12) * lda4;
            const uint32_t * p13 = base + static_cast<size_t>(13) * lda4;
            const uint32_t * p14 = base + static_cast<size_t>(14) * lda4;
            const uint32_t * p15 = base + static_cast<size_t>(15) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 64;
                a0  = wake_dpbusd_zmm(a0,  _mm512_set1_epi32(static_cast<int32_t>(p0[k])),  w0);
                a1  = wake_dpbusd_zmm(a1,  _mm512_set1_epi32(static_cast<int32_t>(p1[k])),  w0);
                a2  = wake_dpbusd_zmm(a2,  _mm512_set1_epi32(static_cast<int32_t>(p2[k])),  w0);
                a3  = wake_dpbusd_zmm(a3,  _mm512_set1_epi32(static_cast<int32_t>(p3[k])),  w0);
                a4  = wake_dpbusd_zmm(a4,  _mm512_set1_epi32(static_cast<int32_t>(p4[k])),  w0);
                a5  = wake_dpbusd_zmm(a5,  _mm512_set1_epi32(static_cast<int32_t>(p5[k])),  w0);
                a6  = wake_dpbusd_zmm(a6,  _mm512_set1_epi32(static_cast<int32_t>(p6[k])),  w0);
                a7  = wake_dpbusd_zmm(a7,  _mm512_set1_epi32(static_cast<int32_t>(p7[k])),  w0);
                a8  = wake_dpbusd_zmm(a8,  _mm512_set1_epi32(static_cast<int32_t>(p8[k])),  w0);
                a9  = wake_dpbusd_zmm(a9,  _mm512_set1_epi32(static_cast<int32_t>(p9[k])),  w0);
                a10 = wake_dpbusd_zmm(a10, _mm512_set1_epi32(static_cast<int32_t>(p10[k])), w0);
                a11 = wake_dpbusd_zmm(a11, _mm512_set1_epi32(static_cast<int32_t>(p11[k])), w0);
                a12 = wake_dpbusd_zmm(a12, _mm512_set1_epi32(static_cast<int32_t>(p12[k])), w0);
                a13 = wake_dpbusd_zmm(a13, _mm512_set1_epi32(static_cast<int32_t>(p13[k])), w0);
                a14 = wake_dpbusd_zmm(a14, _mm512_set1_epi32(static_cast<int32_t>(p14[k])), w0);
                a15 = wake_dpbusd_zmm(a15, _mm512_set1_epi32(static_cast<int32_t>(p15[k])), w0);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(0)  * ldc, a0);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(1)  * ldc, a1);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(2)  * ldc, a2);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(3)  * ldc, a3);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(4)  * ldc, a4);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(5)  * ldc, a5);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(6)  * ldc, a6);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(7)  * ldc, a7);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(8)  * ldc, a8);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(9)  * ldc, a9);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(10) * ldc, a10);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(11) * ldc, a11);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(12) * ldc, a12);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(13) * ldc, a13);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(14) * ldc, a14);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(15) * ldc, a15);
    }
    for (; m + 4 <= M; m += 4) {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * base = a_segs[s] + static_cast<size_t>(m) * lda4;
            const uint32_t * p0 = base + static_cast<size_t>(0) * lda4;
            const uint32_t * p1 = base + static_cast<size_t>(1) * lda4;
            const uint32_t * p2 = base + static_cast<size_t>(2) * lda4;
            const uint32_t * p3 = base + static_cast<size_t>(3) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 64;
                a0 = wake_dpbusd_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(p0[k])), w0);
                a1 = wake_dpbusd_zmm(a1, _mm512_set1_epi32(static_cast<int32_t>(p1[k])), w0);
                a2 = wake_dpbusd_zmm(a2, _mm512_set1_epi32(static_cast<int32_t>(p2[k])), w0);
                a3 = wake_dpbusd_zmm(a3, _mm512_set1_epi32(static_cast<int32_t>(p3[k])), w0);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(0) * ldc, a0);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(1) * ldc, a1);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(2) * ldc, a2);
        WAKE_VNNI_STORE16(cd + static_cast<size_t>(3) * ldc, a3);
    }
    for (; m < M; ++m) {
        __m512i a0 = _mm512_setzero_si512();
        const int8_t * pw0 = w_blk0;
        for (int s = 0; s < NSegs; ++s) {
            const uint32_t * p0 = a_segs[s] + static_cast<size_t>(m) * lda4;
            for (int k = 0; k < seg_k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(pw0));
                pw0 += 64;
                a0 = wake_dpbusd_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(p0[k])), w0);
            }
        }
        WAKE_VNNI_STORE16(C + static_cast<size_t>(m) * ldc, a0);
    }
#undef WAKE_VNNI_STORE16
}

void conv2d_nhwc_vnni_avx512(
    const float * in, int H, int W, int Cin,
    const int8_t * w_pack16, const float * w_scale, const float * w_sum, const float * bias,
    int Cout, int Kh, int Kw,
    bool pad_same, bool apply_emb_act,
    uint8_t * u8_in, uint8_t * u8_pad,
    float * out, int & out_H, int & out_W) noexcept {

    out_H = pad_same ? H : (H - Kh + 1);
    out_W = pad_same ? W : (W - Kw + 1);
    const int K   = Kh * Kw * Cin;
    const int K4  = K >> 2;
    const int M   = out_H * out_W;
    const int n_blk16 = (Cout + 15) >> 4;
    const size_t blk_bytes = static_cast<size_t>(K4) << 6;

    float s_a = 1.0f, amin_ex = 0.0f;
    uint8_t u_zero = 0;
    quantize_layer_u8_avx512(in, static_cast<size_t>(H) * W * Cin, u8_in, s_a, amin_ex, u_zero);

    alignas(64) float eff_sc[112]{};
    alignas(64) float eff_eb[112]{};
    for (int oc = 0; oc < Cout; ++oc) {
        eff_sc[oc] = s_a * w_scale[oc];
        eff_eb[oc] = bias[oc] + amin_ex * w_sum[oc];
    }

    if (Kh == 3 && Kw == 1 && !pad_same) {
        const int cin4 = Cin >> 2;
        const uint32_t * u32 = reinterpret_cast<const uint32_t *>(u8_in);
        const uint32_t * segs[3] = {
            u32,
            u32 + static_cast<size_t>(W) * cin4,
            u32 + static_cast<size_t>(2 * W) * cin4
        };
        int b = 0;
        for (; b + 2 <= n_blk16 && (b + 2) * 16 <= Cout; b += 2) {
            const int n0 = b * 16;
            sgemm_vnni_32x12_avx512<3>(
                segs, cin4, cin4,
                w_pack16 + static_cast<size_t>(b) * blk_bytes,
                w_pack16 + static_cast<size_t>(b + 1) * blk_bytes,
                eff_sc + n0, eff_sc + n0 + 16, eff_eb + n0, eff_eb + n0 + 16,
                out + n0, Cout, M, apply_emb_act);
        }
        for (; b < n_blk16; ++b) {
            const int n0 = b * 16;
            const int rem = std::min(16, Cout - n0);
            const __mmask16 mask = (rem == 16) ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rem) - 1u);
            sgemm_vnni_16x16_avx512<3>(
                segs, cin4, cin4,
                w_pack16 + static_cast<size_t>(b) * blk_bytes,
                eff_sc + n0, eff_eb + n0,
                out + n0, Cout, M, mask, apply_emb_act);
        }
        return;
    }

    // Kh == 1 && Kw == 3 && pad_same: row-pad quantized uint8_t buffer with exact u_zero (4x smaller than FP32!)
    const int row_bytes = W * Cin;
    const int pad_stride = (W + 2) * Cin;
    const int pad_stride4 = pad_stride >> 2;
    const int cin4 = Cin >> 2;
    for (int y = 0; y < H; ++y) {
        uint8_t * dst = u8_pad + static_cast<size_t>(y) * pad_stride;
        std::memset(dst, u_zero, static_cast<size_t>(Cin));
        std::memcpy(dst + Cin, u8_in + static_cast<size_t>(y) * row_bytes, static_cast<size_t>(row_bytes));
        std::memset(dst + static_cast<size_t>(W + 1) * Cin, u_zero, static_cast<size_t>(Cin));
    }
    const uint32_t * u32_pad = reinterpret_cast<const uint32_t *>(u8_pad);
    int b = 0;
    for (; b + 2 <= n_blk16 && (b + 2) * 16 <= Cout; b += 2) {
        const int n0 = b * 16;
        const int8_t * wb0 = w_pack16 + static_cast<size_t>(b) * blk_bytes;
        const int8_t * wb1 = w_pack16 + static_cast<size_t>(b + 1) * blk_bytes;
        for (int y = 0; y < H; ++y) {
            const uint32_t * seg0 = u32_pad + static_cast<size_t>(y) * pad_stride4;
            sgemm_vnni_32x12_avx512<1>(
                &seg0, K4, cin4, wb0, wb1,
                eff_sc + n0, eff_sc + n0 + 16, eff_eb + n0, eff_eb + n0 + 16,
                out + static_cast<size_t>(y * W) * Cout + n0, Cout, W, apply_emb_act);
        }
    }
    for (; b < n_blk16; ++b) {
        const int n0 = b * 16;
        const int rem = std::min(16, Cout - n0);
        const __mmask16 mask = (rem == 16) ? static_cast<__mmask16>(0xFFFFu) : static_cast<__mmask16>((1u << rem) - 1u);
        const int8_t * wb0 = w_pack16 + static_cast<size_t>(b) * blk_bytes;
        for (int y = 0; y < H; ++y) {
            const uint32_t * seg0 = u32_pad + static_cast<size_t>(y) * pad_stride4;
            sgemm_vnni_16x16_avx512<1>(
                &seg0, K4, cin4, wb0,
                eff_sc + n0, eff_eb + n0,
                out + static_cast<size_t>(y * W) * Cout + n0, Cout, W, mask, apply_emb_act);
        }
    }
}

bool wake_has_avx2_fma() noexcept {
    static const bool ok =
        __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma");
    return ok;
}

// AVX-512F + AVX-512VL + FMA 8x24 panel-major micro-kernel (compiled via target attr even in portable x86-64-v3 builds!)
// Computes C[m, 0..23] = act(bias[0..23] + sum_{s=0..NSegs-1} sum_{k=0..seg_k-1} A_s[m*lda + k] * W[(s*seg_k + k)*24 + 0..23])
template <int NSegs>
__attribute__((target("avx512f,avx512vl,fma")))
void sgemm_panel24_avx512(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const __m512 b_lo = _mm512_loadu_ps(bias_24);
    const __m256 b_hi = _mm256_loadu_ps(bias_24 + 16);
    const __m512 v02_512    = _mm512_set1_ps(0.2f);
    const __m512 vneg04_512 = _mm512_set1_ps(-0.4f);
    const __m256 v02_256    = _mm256_set1_ps(0.2f);
    const __m256 vneg04_256 = _mm256_set1_ps(-0.4f);

#define WAKE_STORE_ROW_512(dst, lo, hi) do { \
        __m512 _lo = (lo); \
        __m256 _hi = (hi); \
        if (apply_emb_act) { \
            _lo = _mm512_max_ps(vneg04_512, _mm512_max_ps(_lo, _mm512_mul_ps(_lo, v02_512))); \
            _hi = _mm256_max_ps(vneg04_256, _mm256_max_ps(_hi, _mm256_mul_ps(_hi, v02_256))); \
        } \
        _mm512_storeu_ps((dst), _lo); \
        _mm256_storeu_ps((dst) + 16, _hi); \
    } while (0)

    int m = 0;
    for (; m + 8 <= M; m += 8) {
        __m512 lo0 = b_lo, lo1 = b_lo, lo2 = b_lo, lo3 = b_lo;
        __m512 lo4 = b_lo, lo5 = b_lo, lo6 = b_lo, lo7 = b_lo;
        __m256 hi0 = b_hi, hi1 = b_hi, hi2 = b_hi, hi3 = b_hi;
        __m256 hi4 = b_hi, hi5 = b_hi, hi6 = b_hi, hi7 = b_hi;

        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * base = a_segs[s] + static_cast<size_t>(m) * lda;
            const float * p0 = base + static_cast<size_t>(0) * lda;
            const float * p1 = base + static_cast<size_t>(1) * lda;
            const float * p2 = base + static_cast<size_t>(2) * lda;
            const float * p3 = base + static_cast<size_t>(3) * lda;
            const float * p4 = base + static_cast<size_t>(4) * lda;
            const float * p5 = base + static_cast<size_t>(5) * lda;
            const float * p6 = base + static_cast<size_t>(6) * lda;
            const float * p7 = base + static_cast<size_t>(7) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m512 wlo = _mm512_loadu_ps(bw);
                const __m256 whi = _mm256_loadu_ps(bw + 16);
                bw += 24;
                lo0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[k]), wlo, lo0);
                hi0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), whi, hi0);
                lo1 = _mm512_fmadd_ps(_mm512_set1_ps(p1[k]), wlo, lo1);
                hi1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k]), whi, hi1);
                lo2 = _mm512_fmadd_ps(_mm512_set1_ps(p2[k]), wlo, lo2);
                hi2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k]), whi, hi2);
                lo3 = _mm512_fmadd_ps(_mm512_set1_ps(p3[k]), wlo, lo3);
                hi3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k]), whi, hi3);
                lo4 = _mm512_fmadd_ps(_mm512_set1_ps(p4[k]), wlo, lo4);
                hi4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k]), whi, hi4);
                lo5 = _mm512_fmadd_ps(_mm512_set1_ps(p5[k]), wlo, lo5);
                hi5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k]), whi, hi5);
                lo6 = _mm512_fmadd_ps(_mm512_set1_ps(p6[k]), wlo, lo6);
                hi6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k]), whi, hi6);
                lo7 = _mm512_fmadd_ps(_mm512_set1_ps(p7[k]), wlo, lo7);
                hi7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k]), whi, hi7);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(0) * ldc, lo0, hi0);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(1) * ldc, lo1, hi1);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(2) * ldc, lo2, hi2);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(3) * ldc, lo3, hi3);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(4) * ldc, lo4, hi4);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(5) * ldc, lo5, hi5);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(6) * ldc, lo6, hi6);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(7) * ldc, lo7, hi7);
    }

    for (; m + 4 <= M; m += 4) {
        __m512 lo0 = b_lo, lo1 = b_lo, lo2 = b_lo, lo3 = b_lo;
        __m256 hi0 = b_hi, hi1 = b_hi, hi2 = b_hi, hi3 = b_hi;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * base = a_segs[s] + static_cast<size_t>(m) * lda;
            const float * p0 = base + static_cast<size_t>(0) * lda;
            const float * p1 = base + static_cast<size_t>(1) * lda;
            const float * p2 = base + static_cast<size_t>(2) * lda;
            const float * p3 = base + static_cast<size_t>(3) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m512 wlo = _mm512_loadu_ps(bw);
                const __m256 whi = _mm256_loadu_ps(bw + 16);
                bw += 24;
                lo0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[k]), wlo, lo0);
                hi0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), whi, hi0);
                lo1 = _mm512_fmadd_ps(_mm512_set1_ps(p1[k]), wlo, lo1);
                hi1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k]), whi, hi1);
                lo2 = _mm512_fmadd_ps(_mm512_set1_ps(p2[k]), wlo, lo2);
                hi2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k]), whi, hi2);
                lo3 = _mm512_fmadd_ps(_mm512_set1_ps(p3[k]), wlo, lo3);
                hi3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k]), whi, hi3);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(0) * ldc, lo0, hi0);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(1) * ldc, lo1, hi1);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(2) * ldc, lo2, hi2);
        WAKE_STORE_ROW_512(cd + static_cast<size_t>(3) * ldc, lo3, hi3);
    }

    for (; m < M; ++m) {
        __m512 lo0 = b_lo;
        __m256 hi0 = b_hi;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * p0 = a_segs[s] + static_cast<size_t>(m) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m512 wlo = _mm512_loadu_ps(bw);
                const __m256 whi = _mm256_loadu_ps(bw + 16);
                bw += 24;
                lo0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[k]), wlo, lo0);
                hi0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), whi, hi0);
            }
        }
        WAKE_STORE_ROW_512(C + static_cast<size_t>(m) * ldc, lo0, hi0);
    }
#undef WAKE_STORE_ROW_512
}

template <int NSegs>
__attribute__((target("avx2,fma")))
void sgemm_panel24_avx2(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const __m256 b0 = _mm256_loadu_ps(bias_24);
    const __m256 b1 = _mm256_loadu_ps(bias_24 + 8);
    const __m256 b2 = _mm256_loadu_ps(bias_24 + 16);
    const __m256 v02    = _mm256_set1_ps(0.2f);
    const __m256 vneg04 = _mm256_set1_ps(-0.4f);

#define WAKE_STORE_ROW_256(dst, r0, r1, r2) do { \
        __m256 _r0 = (r0), _r1 = (r1), _r2 = (r2); \
        if (apply_emb_act) { \
            _r0 = _mm256_max_ps(vneg04, _mm256_max_ps(_r0, _mm256_mul_ps(_r0, v02))); \
            _r1 = _mm256_max_ps(vneg04, _mm256_max_ps(_r1, _mm256_mul_ps(_r1, v02))); \
            _r2 = _mm256_max_ps(vneg04, _mm256_max_ps(_r2, _mm256_mul_ps(_r2, v02))); \
        } \
        _mm256_storeu_ps((dst), _r0); \
        _mm256_storeu_ps((dst) + 8, _r1); \
        _mm256_storeu_ps((dst) + 16, _r2); \
    } while (0)

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        __m256 a0_0 = b0, a0_1 = b1, a0_2 = b2;
        __m256 a1_0 = b0, a1_1 = b1, a1_2 = b2;
        __m256 a2_0 = b0, a2_1 = b1, a2_2 = b2;
        __m256 a3_0 = b0, a3_1 = b1, a3_2 = b2;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * base = a_segs[s] + static_cast<size_t>(m) * lda;
            const float * p0 = base + static_cast<size_t>(0) * lda;
            const float * p1 = base + static_cast<size_t>(1) * lda;
            const float * p2 = base + static_cast<size_t>(2) * lda;
            const float * p3 = base + static_cast<size_t>(3) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m256 w0 = _mm256_loadu_ps(bw);
                const __m256 w1 = _mm256_loadu_ps(bw + 8);
                const __m256 w2 = _mm256_loadu_ps(bw + 16);
                bw += 24;
                __m256 av = _mm256_broadcast_ss(p0 + k);
                a0_0 = _mm256_fmadd_ps(av, w0, a0_0);
                a0_1 = _mm256_fmadd_ps(av, w1, a0_1);
                a0_2 = _mm256_fmadd_ps(av, w2, a0_2);
                av = _mm256_broadcast_ss(p1 + k);
                a1_0 = _mm256_fmadd_ps(av, w0, a1_0);
                a1_1 = _mm256_fmadd_ps(av, w1, a1_1);
                a1_2 = _mm256_fmadd_ps(av, w2, a1_2);
                av = _mm256_broadcast_ss(p2 + k);
                a2_0 = _mm256_fmadd_ps(av, w0, a2_0);
                a2_1 = _mm256_fmadd_ps(av, w1, a2_1);
                a2_2 = _mm256_fmadd_ps(av, w2, a2_2);
                av = _mm256_broadcast_ss(p3 + k);
                a3_0 = _mm256_fmadd_ps(av, w0, a3_0);
                a3_1 = _mm256_fmadd_ps(av, w1, a3_1);
                a3_2 = _mm256_fmadd_ps(av, w2, a3_2);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        WAKE_STORE_ROW_256(cd + static_cast<size_t>(0) * ldc, a0_0, a0_1, a0_2);
        WAKE_STORE_ROW_256(cd + static_cast<size_t>(1) * ldc, a1_0, a1_1, a1_2);
        WAKE_STORE_ROW_256(cd + static_cast<size_t>(2) * ldc, a2_0, a2_1, a2_2);
        WAKE_STORE_ROW_256(cd + static_cast<size_t>(3) * ldc, a3_0, a3_1, a3_2);
    }

    for (; m < M; ++m) {
        __m256 a0_0 = b0, a0_1 = b1, a0_2 = b2;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * p0 = a_segs[s] + static_cast<size_t>(m) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m256 w0 = _mm256_loadu_ps(bw);
                const __m256 w1 = _mm256_loadu_ps(bw + 8);
                const __m256 w2 = _mm256_loadu_ps(bw + 16);
                bw += 24;
                const __m256 av = _mm256_broadcast_ss(p0 + k);
                a0_0 = _mm256_fmadd_ps(av, w0, a0_0);
                a0_1 = _mm256_fmadd_ps(av, w1, a0_1);
                a0_2 = _mm256_fmadd_ps(av, w2, a0_2);
            }
        }
        WAKE_STORE_ROW_256(C + static_cast<size_t>(m) * ldc, a0_0, a0_1, a0_2);
    }
#undef WAKE_STORE_ROW_256
}
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
template <int NSegs>
void sgemm_panel24_avx2_msvc(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const __m256 b0 = _mm256_loadu_ps(bias_24);
    const __m256 b1 = _mm256_loadu_ps(bias_24 + 8);
    const __m256 b2 = _mm256_loadu_ps(bias_24 + 16);
    const __m256 v02    = _mm256_set1_ps(0.2f);
    const __m256 vneg04 = _mm256_set1_ps(-0.4f);

    auto store_row = [&](float * dst, __m256 r0, __m256 r1, __m256 r2) {
        if (apply_emb_act) {
            r0 = _mm256_max_ps(vneg04, _mm256_max_ps(r0, _mm256_mul_ps(r0, v02)));
            r1 = _mm256_max_ps(vneg04, _mm256_max_ps(r1, _mm256_mul_ps(r1, v02)));
            r2 = _mm256_max_ps(vneg04, _mm256_max_ps(r2, _mm256_mul_ps(r2, v02)));
        }
        _mm256_storeu_ps(dst, r0);
        _mm256_storeu_ps(dst + 8, r1);
        _mm256_storeu_ps(dst + 16, r2);
    };

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        __m256 a0_0 = b0, a0_1 = b1, a0_2 = b2;
        __m256 a1_0 = b0, a1_1 = b1, a1_2 = b2;
        __m256 a2_0 = b0, a2_1 = b1, a2_2 = b2;
        __m256 a3_0 = b0, a3_1 = b1, a3_2 = b2;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * base = a_segs[s] + static_cast<size_t>(m) * lda;
            const float * p0 = base + static_cast<size_t>(0) * lda;
            const float * p1 = base + static_cast<size_t>(1) * lda;
            const float * p2 = base + static_cast<size_t>(2) * lda;
            const float * p3 = base + static_cast<size_t>(3) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m256 w0 = _mm256_loadu_ps(bw);
                const __m256 w1 = _mm256_loadu_ps(bw + 8);
                const __m256 w2 = _mm256_loadu_ps(bw + 16);
                bw += 24;
                __m256 av = _mm256_broadcast_ss(p0 + k);
                a0_0 = _mm256_fmadd_ps(av, w0, a0_0);
                a0_1 = _mm256_fmadd_ps(av, w1, a0_1);
                a0_2 = _mm256_fmadd_ps(av, w2, a0_2);
                av = _mm256_broadcast_ss(p1 + k);
                a1_0 = _mm256_fmadd_ps(av, w0, a1_0);
                a1_1 = _mm256_fmadd_ps(av, w1, a1_1);
                a1_2 = _mm256_fmadd_ps(av, w2, a1_2);
                av = _mm256_broadcast_ss(p2 + k);
                a2_0 = _mm256_fmadd_ps(av, w0, a2_0);
                a2_1 = _mm256_fmadd_ps(av, w1, a2_1);
                a2_2 = _mm256_fmadd_ps(av, w2, a2_2);
                av = _mm256_broadcast_ss(p3 + k);
                a3_0 = _mm256_fmadd_ps(av, w0, a3_0);
                a3_1 = _mm256_fmadd_ps(av, w1, a3_1);
                a3_2 = _mm256_fmadd_ps(av, w2, a3_2);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        store_row(cd + static_cast<size_t>(0) * ldc, a0_0, a0_1, a0_2);
        store_row(cd + static_cast<size_t>(1) * ldc, a1_0, a1_1, a1_2);
        store_row(cd + static_cast<size_t>(2) * ldc, a2_0, a2_1, a2_2);
        store_row(cd + static_cast<size_t>(3) * ldc, a3_0, a3_1, a3_2);
    }

    for (; m < M; ++m) {
        __m256 a0_0 = b0, a0_1 = b1, a0_2 = b2;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * p0 = a_segs[s] + static_cast<size_t>(m) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const __m256 w0 = _mm256_loadu_ps(bw);
                const __m256 w1 = _mm256_loadu_ps(bw + 8);
                const __m256 w2 = _mm256_loadu_ps(bw + 16);
                bw += 24;
                const __m256 av = _mm256_broadcast_ss(p0 + k);
                a0_0 = _mm256_fmadd_ps(av, w0, a0_0);
                a0_1 = _mm256_fmadd_ps(av, w1, a0_1);
                a0_2 = _mm256_fmadd_ps(av, w2, a0_2);
            }
        }
        store_row(C + static_cast<size_t>(m) * ldc, a0_0, a0_1, a0_2);
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
template <int NSegs>
void sgemm_panel24_neon(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {

    const float32x4_t b0 = vld1q_f32(bias_24 + 0);
    const float32x4_t b1 = vld1q_f32(bias_24 + 4);
    const float32x4_t b2 = vld1q_f32(bias_24 + 8);
    const float32x4_t b3 = vld1q_f32(bias_24 + 12);
    const float32x4_t b4 = vld1q_f32(bias_24 + 16);
    const float32x4_t b5 = vld1q_f32(bias_24 + 20);
    const float32x4_t v02    = vdupq_n_f32(0.2f);
    const float32x4_t vneg04 = vdupq_n_f32(-0.4f);

    auto store_row = [&](float * dst, float32x4_t r0, float32x4_t r1, float32x4_t r2,
                         float32x4_t r3, float32x4_t r4, float32x4_t r5) {
        if (apply_emb_act) {
            r0 = vmaxq_f32(vneg04, vmaxq_f32(r0, vmulq_f32(r0, v02)));
            r1 = vmaxq_f32(vneg04, vmaxq_f32(r1, vmulq_f32(r1, v02)));
            r2 = vmaxq_f32(vneg04, vmaxq_f32(r2, vmulq_f32(r2, v02)));
            r3 = vmaxq_f32(vneg04, vmaxq_f32(r3, vmulq_f32(r3, v02)));
            r4 = vmaxq_f32(vneg04, vmaxq_f32(r4, vmulq_f32(r4, v02)));
            r5 = vmaxq_f32(vneg04, vmaxq_f32(r5, vmulq_f32(r5, v02)));
        }
        vst1q_f32(dst + 0,  r0);
        vst1q_f32(dst + 4,  r1);
        vst1q_f32(dst + 8,  r2);
        vst1q_f32(dst + 12, r3);
        vst1q_f32(dst + 16, r4);
        vst1q_f32(dst + 20, r5);
    };

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        float32x4_t a0_0 = b0, a0_1 = b1, a0_2 = b2, a0_3 = b3, a0_4 = b4, a0_5 = b5;
        float32x4_t a1_0 = b0, a1_1 = b1, a1_2 = b2, a1_3 = b3, a1_4 = b4, a1_5 = b5;
        float32x4_t a2_0 = b0, a2_1 = b1, a2_2 = b2, a2_3 = b3, a2_4 = b4, a2_5 = b5;
        float32x4_t a3_0 = b0, a3_1 = b1, a3_2 = b2, a3_3 = b3, a3_4 = b4, a3_5 = b5;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * base = a_segs[s] + static_cast<size_t>(m) * lda;
            const float * p0 = base + static_cast<size_t>(0) * lda;
            const float * p1 = base + static_cast<size_t>(1) * lda;
            const float * p2 = base + static_cast<size_t>(2) * lda;
            const float * p3 = base + static_cast<size_t>(3) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const float av4[4] = {p0[k], p1[k], p2[k], p3[k]};
                const float32x4_t av = vld1q_f32(av4);
                const float32x4_t w0 = vld1q_f32(bw + 0);
                const float32x4_t w1 = vld1q_f32(bw + 4);
                const float32x4_t w2 = vld1q_f32(bw + 8);
                a0_0 = vfmaq_laneq_f32(a0_0, w0, av, 0); a1_0 = vfmaq_laneq_f32(a1_0, w0, av, 1);
                a2_0 = vfmaq_laneq_f32(a2_0, w0, av, 2); a3_0 = vfmaq_laneq_f32(a3_0, w0, av, 3);
                a0_1 = vfmaq_laneq_f32(a0_1, w1, av, 0); a1_1 = vfmaq_laneq_f32(a1_1, w1, av, 1);
                a2_1 = vfmaq_laneq_f32(a2_1, w1, av, 2); a3_1 = vfmaq_laneq_f32(a3_1, w1, av, 3);
                a0_2 = vfmaq_laneq_f32(a0_2, w2, av, 0); a1_2 = vfmaq_laneq_f32(a1_2, w2, av, 1);
                a2_2 = vfmaq_laneq_f32(a2_2, w2, av, 2); a3_2 = vfmaq_laneq_f32(a3_2, w2, av, 3);

                const float32x4_t w3 = vld1q_f32(bw + 12);
                const float32x4_t w4 = vld1q_f32(bw + 16);
                const float32x4_t w5 = vld1q_f32(bw + 20);
                bw += 24;
                a0_3 = vfmaq_laneq_f32(a0_3, w3, av, 0); a1_3 = vfmaq_laneq_f32(a1_3, w3, av, 1);
                a2_3 = vfmaq_laneq_f32(a2_3, w3, av, 2); a3_3 = vfmaq_laneq_f32(a3_3, w3, av, 3);
                a0_4 = vfmaq_laneq_f32(a0_4, w4, av, 0); a1_4 = vfmaq_laneq_f32(a1_4, w4, av, 1);
                a2_4 = vfmaq_laneq_f32(a2_4, w4, av, 2); a3_4 = vfmaq_laneq_f32(a3_4, w4, av, 3);
                a0_5 = vfmaq_laneq_f32(a0_5, w5, av, 0); a1_5 = vfmaq_laneq_f32(a1_5, w5, av, 1);
                a2_5 = vfmaq_laneq_f32(a2_5, w5, av, 2); a3_5 = vfmaq_laneq_f32(a3_5, w5, av, 3);
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        store_row(cd + static_cast<size_t>(0) * ldc, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5);
        store_row(cd + static_cast<size_t>(1) * ldc, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5);
        store_row(cd + static_cast<size_t>(2) * ldc, a2_0, a2_1, a2_2, a2_3, a2_4, a2_5);
        store_row(cd + static_cast<size_t>(3) * ldc, a3_0, a3_1, a3_2, a3_3, a3_4, a3_5);
    }

    for (; m < M; ++m) {
        float32x4_t a0 = b0, a1 = b1, a2 = b2, a3 = b3, a4 = b4, a5 = b5;
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * p0 = a_segs[s] + static_cast<size_t>(m) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const float32x4_t av = vdupq_n_f32(p0[k]);
                a0 = vfmaq_f32(a0, vld1q_f32(bw + 0),  av);
                a1 = vfmaq_f32(a1, vld1q_f32(bw + 4),  av);
                a2 = vfmaq_f32(a2, vld1q_f32(bw + 8),  av);
                a3 = vfmaq_f32(a3, vld1q_f32(bw + 12), av);
                a4 = vfmaq_f32(a4, vld1q_f32(bw + 16), av);
                a5 = vfmaq_f32(a5, vld1q_f32(bw + 20), av);
                bw += 24;
            }
        }
        store_row(C + static_cast<size_t>(m) * ldc, a0, a1, a2, a3, a4, a5);
    }
}
#endif

template <int NSegs>
void sgemm_panel24_scalar(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {
    for (int m = 0; m < M; ++m) {
        alignas(64) float acc[24];
        for (int j = 0; j < 24; ++j) acc[j] = bias_24[j];
        const float * bw = panel_w;
        for (int s = 0; s < NSegs; ++s) {
            const float * p0 = a_segs[s] + static_cast<size_t>(m) * lda;
            for (int k = 0; k < seg_k; ++k) {
                const float v = p0[k];
                for (int j = 0; j < 24; ++j) acc[j] += v * bw[j];
                bw += 24;
            }
        }
        float * cd = C + static_cast<size_t>(m) * ldc;
        if (apply_emb_act) {
            for (int j = 0; j < 24; ++j) cd[j] = emb_act(acc[j]);
        } else {
            for (int j = 0; j < 24; ++j) cd[j] = acc[j];
        }
    }
}

template <int NSegs>
void sgemm_panel24_dispatch(
    const float * const * a_segs,
    int seg_k,
    int lda,
    const float * __restrict panel_w,
    const float * __restrict bias_24,
    float * __restrict C,
    int ldc,
    int M,
    bool apply_emb_act) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    if (wake_has_avx512f_vl_fma()) {
        sgemm_panel24_avx512<NSegs>(a_segs, seg_k, lda, panel_w, bias_24, C, ldc, M, apply_emb_act);
        return;
    }
    if (wake_has_avx2_fma()) {
        sgemm_panel24_avx2<NSegs>(a_segs, seg_k, lda, panel_w, bias_24, C, ldc, M, apply_emb_act);
        return;
    }
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
    sgemm_panel24_avx2_msvc<NSegs>(a_segs, seg_k, lda, panel_w, bias_24, C, ldc, M, apply_emb_act);
    return;
#elif defined(__aarch64__) || defined(_M_ARM64)
    sgemm_panel24_neon<NSegs>(a_segs, seg_k, lda, panel_w, bias_24, C, ldc, M, apply_emb_act);
    return;
#endif
    sgemm_panel24_scalar<NSegs>(a_segs, seg_k, lda, panel_w, bias_24, C, ldc, M, apply_emb_act);
}

// Zero-im2col + L1-resident panel-24 SIMD Conv2D (NHWC, stride=(1,1), Cout % 24 == 0).
// Eliminates col_buf write/read traffic completely on Kh=3,Kw=1 layers (10/20 convs) and
// reduces it 3x to a single row-pad copy on Kh=1,Kw=3 layers (9/20 convs), while keeping each
// K x 24 weight panel (<= 27.6 KB) pinned in L1D across all output pixels!
void conv2d_nhwc_panels24(
    const float * in, int H, int W, int Cin,
    const float * w_panels, const float * bias,
    int Cout, int Kh, int Kw,
    bool pad_same, bool apply_emb_act,
    float * col_buf,
    float * out, int & out_H, int & out_W) noexcept {

    const int pad_h = pad_same ? (Kh - 1) / 2 : 0;
    const int pad_w = pad_same ? (Kw - 1) / 2 : 0;
    out_H = pad_same ? H : (H - Kh + 1);
    out_W = pad_same ? W : (W - Kw + 1);
    const int K = Kh * Kw * Cin;
    const int M = out_H * out_W;
    const int n_panels = Cout / 24;

    if (Kh == 3 && Kw == 1 && !pad_same) {
        // Direct 3-segment zero-copy GEMM from `in`: zero col_buf writes, exact same sum order!
        const float * segs[3] = {
            in,
            in + static_cast<size_t>(W) * Cin,
            in + static_cast<size_t>(2 * W) * Cin
        };
        for (int p = 0; p < n_panels; ++p) {
            const int n0 = p * 24;
            const float * panel_w = w_panels + static_cast<size_t>(p) * K * 24;
            sgemm_panel24_dispatch<3>(segs, Cin, Cin, panel_w, bias + n0, out + n0, Cout, M, apply_emb_act);
        }
        return;
    }

    if (Kh == 1 && Kw == 3 && pad_same) {
        // Row-pad once into col_buf as [H, W+2, Cin] (3x smaller than im2col, H memcpys instead of H*W!)
        const int row_elems = W * Cin;
        const int pad_stride = (W + 2) * Cin;
        for (int y = 0; y < H; ++y) {
            float * dst = col_buf + static_cast<size_t>(y) * pad_stride;
            std::memset(dst, 0, static_cast<size_t>(Cin) * sizeof(float));
            std::memcpy(dst + Cin, in + static_cast<size_t>(y) * row_elems, static_cast<size_t>(row_elems) * sizeof(float));
            std::memset(dst + static_cast<size_t>(W + 1) * Cin, 0, static_cast<size_t>(Cin) * sizeof(float));
        }
        // Outer loop over panels keeps K x 24 weights (6.9 - 27.6 KB) pinned in L1D across all H rows!
        for (int p = 0; p < n_panels; ++p) {
            const int n0 = p * 24;
            const float * panel_w = w_panels + static_cast<size_t>(p) * K * 24;
            for (int y = 0; y < H; ++y) {
                const float * seg0 = col_buf + static_cast<size_t>(y) * pad_stride;
                sgemm_panel24_dispatch<1>(&seg0, K, Cin, panel_w, bias + n0,
                                          out + static_cast<size_t>(y * W) * Cout + n0, Cout, W, apply_emb_act);
            }
        }
        return;
    }

    // Generic fallback (e.g. stem Conv0: 3x3, Cin=1 -> K=9, M=2368)
    for (int y = 0; y < out_H; ++y) {
        for (int x = 0; x < out_W; ++x) {
            float * dst = col_buf + static_cast<size_t>(y * out_W + x) * K;
            int k_off = 0;
            for (int ky = 0; ky < Kh; ++ky) {
                const int iy = y + ky - pad_h;
                for (int kx = 0; kx < Kw; ++kx) {
                    const int ix = x + kx - pad_w;
                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                        std::memset(dst + k_off, 0, static_cast<size_t>(Cin) * sizeof(float));
                    } else {
                        std::memcpy(dst + k_off,
                                    in + static_cast<size_t>(iy * W + ix) * Cin,
                                    static_cast<size_t>(Cin) * sizeof(float));
                    }
                    k_off += Cin;
                }
            }
        }
    }
    const float * seg0 = col_buf;
    for (int p = 0; p < n_panels; ++p) {
        const int n0 = p * 24;
        const float * panel_w = w_panels + static_cast<size_t>(p) * K * 24;
        sgemm_panel24_dispatch<1>(&seg0, K, K, panel_w, bias + n0, out + n0, Cout, M, apply_emb_act);
    }
}

// Cache- and SIMD-friendly SGEMM: C[M, N] = act(A[M, K] * B[K, N] + bias[N])
// B is pre-packed row-major [K, N] so inner loops over N (always 24, 48, 72, or 96!)
// auto-vectorize cleanly into contiguous AVX-512 / AVX2 FMA streams with 4-row register blocking.
void sgemm_bias_act(
    const float * __restrict A,
    const float * __restrict B,
    const float * __restrict bias,
    float * __restrict C,
    int M, int K, int N,
    bool apply_emb_act) noexcept {

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float * a0 = A + static_cast<size_t>(m + 0) * K;
        const float * a1 = A + static_cast<size_t>(m + 1) * K;
        const float * a2 = A + static_cast<size_t>(m + 2) * K;
        const float * a3 = A + static_cast<size_t>(m + 3) * K;
        float * c0 = C + static_cast<size_t>(m + 0) * N;
        float * c1 = C + static_cast<size_t>(m + 1) * N;
        float * c2 = C + static_cast<size_t>(m + 2) * N;
        float * c3 = C + static_cast<size_t>(m + 3) * N;

        // Tile N in chunks of 24 (exact divisor of 24, 48, 72, 96!) so 4*24 floats live in registers/L1
        for (int n0 = 0; n0 < N; n0 += 24) {
            const int nb = std::min(24, N - n0);
            alignas(64) float acc0[24];
            alignas(64) float acc1[24];
            alignas(64) float acc2[24];
            alignas(64) float acc3[24];
            for (int j = 0; j < nb; ++j) {
                const float bv = bias[n0 + j];
                acc0[j] = bv;
                acc1[j] = bv;
                acc2[j] = bv;
                acc3[j] = bv;
            }
            for (int k = 0; k < K; ++k) {
                const float * bw = B + static_cast<size_t>(k) * N + n0;
                const float v0 = a0[k];
                const float v1 = a1[k];
                const float v2 = a2[k];
                const float v3 = a3[k];
                for (int j = 0; j < nb; ++j) {
                    const float w = bw[j];
                    acc0[j] += v0 * w;
                    acc1[j] += v1 * w;
                    acc2[j] += v2 * w;
                    acc3[j] += v3 * w;
                }
            }
            if (apply_emb_act) {
                for (int j = 0; j < nb; ++j) {
                    c0[n0 + j] = emb_act(acc0[j]);
                    c1[n0 + j] = emb_act(acc1[j]);
                    c2[n0 + j] = emb_act(acc2[j]);
                    c3[n0 + j] = emb_act(acc3[j]);
                }
            } else {
                for (int j = 0; j < nb; ++j) {
                    c0[n0 + j] = acc0[j];
                    c1[n0 + j] = acc1[j];
                    c2[n0 + j] = acc2[j];
                    c3[n0 + j] = acc3[j];
                }
            }
        }
    }

    for (; m < M; ++m) {
        const float * a0 = A + static_cast<size_t>(m) * K;
        float * c0 = C + static_cast<size_t>(m) * N;
        for (int n0 = 0; n0 < N; n0 += 24) {
            const int nb = std::min(24, N - n0);
            alignas(64) float acc0[24];
            for (int j = 0; j < nb; ++j) acc0[j] = bias[n0 + j];
            for (int k = 0; k < K; ++k) {
                const float * bw = B + static_cast<size_t>(k) * N + n0;
                const float v0 = a0[k];
                for (int j = 0; j < nb; ++j) acc0[j] += v0 * bw[j];
            }
            if (apply_emb_act) {
                for (int j = 0; j < nb; ++j) c0[n0 + j] = emb_act(acc0[j]);
            } else {
                for (int j = 0; j < nb; ++j) c0[n0 + j] = acc0[j];
            }
        }
    }
}

// Fast im2col + packed SGEMM Conv2D (NHWC, stride=(1,1), SAME or VALID)
// w_packed is pre-transposed to [Kh * Kw * Cin, Cout].
void conv2d_nhwc_fast(
    const float * in, int H, int W, int Cin,
    const float * w_packed, const float * bias,
    int Cout, int Kh, int Kw,
    bool pad_same, bool apply_emb_act,
    float * col_buf,
    float * out, int & out_H, int & out_W) noexcept {

    const int pad_h = pad_same ? (Kh - 1) / 2 : 0;
    const int pad_w = pad_same ? (Kw - 1) / 2 : 0;
    out_H = pad_same ? H : (H - Kh + 1);
    out_W = pad_same ? W : (W - Kw + 1);
    const int K = Kh * Kw * Cin;
    const int M = out_H * out_W;

    if (Kh == 1 && Kw == 3 && pad_same) {
        // Interior pixels (x in [1..W-2]) are already contiguous 3*Cin slices in NHWC!
        for (int y = 0; y < H; ++y) {
            const float * row_in = in + static_cast<size_t>(y * W) * Cin;
            float * col_row = col_buf + static_cast<size_t>(y * W) * K;
            // x = 0: [zeros, in[0], in[1]]
            std::memset(col_row, 0, static_cast<size_t>(Cin) * sizeof(float));
            std::memcpy(col_row + Cin, row_in, static_cast<size_t>(2 * Cin) * sizeof(float));
            // x = 1 .. W-2: contiguous copy of 3*Cin
            for (int x = 1; x < W - 1; ++x) {
                std::memcpy(col_row + static_cast<size_t>(x) * K,
                            row_in + static_cast<size_t>(x - 1) * Cin,
                            static_cast<size_t>(K) * sizeof(float));
            }
            // x = W-1: [in[W-2], in[W-1], zeros]
            float * last = col_row + static_cast<size_t>(W - 1) * K;
            std::memcpy(last, row_in + static_cast<size_t>(W - 2) * Cin, static_cast<size_t>(2 * Cin) * sizeof(float));
            std::memset(last + 2 * Cin, 0, static_cast<size_t>(Cin) * sizeof(float));
        }
    } else if (Kh == 3 && Kw == 1 && !pad_same) {
        for (int y = 0; y < out_H; ++y) {
            const float * r0 = in + static_cast<size_t>((y + 0) * W) * Cin;
            const float * r1 = in + static_cast<size_t>((y + 1) * W) * Cin;
            const float * r2 = in + static_cast<size_t>((y + 2) * W) * Cin;
            for (int x = 0; x < W; ++x) {
                float * dst = col_buf + static_cast<size_t>(y * W + x) * K;
                std::memcpy(dst,           r0 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
                std::memcpy(dst + Cin,     r1 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
                std::memcpy(dst + 2 * Cin, r2 + static_cast<size_t>(x) * Cin, static_cast<size_t>(Cin) * sizeof(float));
            }
        }
    } else {
        for (int y = 0; y < out_H; ++y) {
            for (int x = 0; x < out_W; ++x) {
                float * dst = col_buf + static_cast<size_t>(y * out_W + x) * K;
                int k_off = 0;
                for (int ky = 0; ky < Kh; ++ky) {
                    const int iy = y + ky - pad_h;
                    for (int kx = 0; kx < Kw; ++kx) {
                        const int ix = x + kx - pad_w;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                            std::memset(dst + k_off, 0, static_cast<size_t>(Cin) * sizeof(float));
                        } else {
                            std::memcpy(dst + k_off,
                                        in + static_cast<size_t>(iy * W + ix) * Cin,
                                        static_cast<size_t>(Cin) * sizeof(float));
                        }
                        k_off += Cin;
                    }
                }
            }
        }
    }

    sgemm_bias_act(col_buf, w_packed, bias, out, M, K, Cout, apply_emb_act);
}

void maxpool2d_nhwc(
    const float * in, int H, int W, int C,
    int kh, int kw, int sh, int sw,
    float * out, int & out_H, int & out_W) noexcept {
    out_H = (H - kh) / sh + 1;
    out_W = (W - kw) / sw + 1;
    for (int y = 0; y < out_H; ++y) {
        for (int x = 0; x < out_W; ++x) {
            float * dst = out + static_cast<size_t>(y * out_W + x) * C;
            for (int c = 0; c < C; ++c) dst[c] = -1e30f;
            for (int ky = 0; ky < kh; ++ky) {
                for (int kx = 0; kx < kw; ++kx) {
                    const float * src = in + static_cast<size_t>((y * sh + ky) * W + (x * sw + kx)) * C;
                    for (int c = 0; c < C; ++c) {
                        if (src[c] > dst[c]) dst[c] = src[c];
                    }
                }
            }
        }
    }
}

void fc_vec(const float * __restrict x, int in_d, const float * __restrict w, const float * __restrict b, int out_d, float * __restrict y) noexcept {
    for (int o = 0; o < out_d; ++o) {
        const float * row = w + static_cast<size_t>(o) * in_d;
        float acc = b[o];
        for (int i = 0; i < in_d; ++i) acc += x[i] * row[i];
        y[o] = acc;
    }
}

void layernorm_relu(float * x, int d, const float * gamma, const float * beta) noexcept {
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) mean += x[i];
    mean /= static_cast<float>(d);
    float var = 0.0f;
    for (int i = 0; i < d; ++i) {
        const float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= static_cast<float>(d);
    const float inv = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < d; ++i) {
        const float v = (x[i] - mean) * inv * gamma[i] + beta[i];
        x[i] = (v > 0.0f) ? v : 0.0f;
    }
}

std::string make_phrase(const std::string & id) {
    std::string out;
    bool cap = true;
    for (char c : id) {
        if (c == '_' || c == '-') {
            out.push_back(' ');
            cap = true;
        } else {
            out.push_back(cap ? static_cast<char>(std::toupper(static_cast<unsigned char>(c))) : c);
            cap = false;
        }
    }
    return out;
}

struct MlpHead {
    int in_dim = 1536;
    int hidden = 128;
    bool has_ln = true;
    std::vector<float> fc1_w, fc1_b, ln1_w, ln1_b;
    std::vector<float> fc2_w, fc2_b, ln2_w, ln2_b;
    std::vector<float> fc3_w, fc3_b;

    float run(const float * x) const noexcept {
        alignas(64) float h1[256];
        alignas(64) float h2[256];
        fc_vec(x, in_dim, fc1_w.data(), fc1_b.data(), hidden, h1);
        if (has_ln) {
            layernorm_relu(h1, hidden, ln1_w.data(), ln1_b.data());
        } else {
            for (int i = 0; i < hidden; ++i) if (h1[i] < 0.0f) h1[i] = 0.0f;
        }
        fc_vec(h1, hidden, fc2_w.data(), fc2_b.data(), hidden, h2);
        if (has_ln) {
            layernorm_relu(h2, hidden, ln2_w.data(), ln2_b.data());
        } else {
            for (int i = 0; i < hidden; ++i) if (h2[i] < 0.0f) h2[i] = 0.0f;
        }
        float logit = 0.0f;
        fc_vec(h2, hidden, fc3_w.data(), fc3_b.data(), 1, &logit);
        return sigmoid_f(logit);
    }
};

struct ConvWeights {
    int cout = 0, kh = 0, kw = 0, cin = 0;
    std::vector<float>    w_packed;   // [Kh * Kw * Cin, Cout] (fallback / ABBA kill-switch)
    std::vector<float>    w_panels;   // [Cout / 24, Kh * Kw * Cin, 24] L1-resident FP32 SIMD panels
    std::vector<uint16_t> w_bf16_p16; // [(Cout+15)/16, (K/2), 16, 2] hardware AVX-512 BF16 Pack16
    std::vector<int8_t>   w_pack16;   // [(Cout+15)/16, (K/4), 16, 4] opt-in INT8 VNNI512 Pack16
    std::vector<float>    w_scale16;  // [Cout_pad16] per-channel weight scale
    std::vector<float>    w_sum16;    // [Cout_pad16] precomputed sum_k W[k, oc] for exact zero-point bias
    std::vector<float>    b;
};

struct ClassifierEntry {
    WakeWordModelInfo info;
    MlpHead           primary;
    MlpHead           stage2;
};

bool load_f32_tensor(ggml_context * ctx, const std::string & name, std::vector<float> & dst, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t || t->type != GGML_TYPE_F32) {
        if (err) *err = "Missing or non-F32 GGUF tensor: " + name;
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    dst.resize(n);
    std::memcpy(dst.data(), t->data, n * sizeof(float));
    return true;
}

} // namespace

struct WakeWordEngine::Impl {
    bool                           loaded = false;
    std::array<float, 512>         stft_window{};
    std::vector<float>             mel_fb;      // [257, 32]
    std::vector<float>             mel_fb_t;    // [32, 257] transposed for SIMD dot products!
    std::array<uint16_t, 32>       mel_b0{};    // first nonzero bin per mel band (exact sparse span)
    std::array<uint16_t, 32>       mel_b1{};    // exclusive end nonzero bin per mel band
    std::array<ConvWeights, 20>    emb_convs;
    std::array<float, 32>          zero_mel_row{};
    std::array<float, 96>          zero_emb{};
    std::vector<WakeWordModelInfo> model_infos;
    std::unordered_map<std::string, ClassifierEntry> classifiers;
};

WakeWordEngine::WakeWordEngine() : impl_(std::make_unique<Impl>()) {}
WakeWordEngine::~WakeWordEngine() = default;
WakeWordEngine::WakeWordEngine(WakeWordEngine &&) noexcept = default;
WakeWordEngine & WakeWordEngine::operator=(WakeWordEngine &&) noexcept = default;

bool WakeWordEngine::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

const std::vector<WakeWordModelInfo> & WakeWordEngine::models() const noexcept {
    return impl_->model_infos;
}

bool WakeWordEngine::has_model(const std::string & name) const noexcept {
    return impl_ && impl_->classifiers.find(name) != impl_->classifiers.end();
}

void WakeWordEngine::unload() {
    if (!impl_) return;
    impl_->loaded = false;
    impl_->mel_fb.clear();
    impl_->mel_fb_t.clear();
    impl_->model_infos.clear();
    impl_->classifiers.clear();
}

bool WakeWordEngine::load(const std::string & gguf_path, std::string * err) {
    unload();
    platform::MappedFile mapped;
    const bool use_mmap = mapped.open(gguf_path, nullptr);
    ggml_context * ctx = nullptr;
    gguf_init_params params{/*no_alloc=*/use_mmap, &ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx || !ctx) {
        if (err) *err = "Failed to load openWakeWord GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (ctx) ggml_free(ctx);
        return false;
    }

    auto cleanup = [&]() {
        gguf_free(gctx);
        ggml_free(ctx);
        mapped.close();
    };

    if (use_mmap) {
        const size_t data_off = gguf_get_data_offset(gctx);
        if (data_off >= mapped.size()) {
            if (err) *err = "Invalid GGUF data offset in openWakeWord: " + gguf_path;
            cleanup();
            return false;
        }
        uint8_t * base = mapped.data() + data_off;
        const size_t data_sz = mapped.size() - data_off;
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(gctx, i);
            ggml_tensor * t = ggml_get_tensor(ctx, tname);
            if (!t) continue;
            const size_t toff = gguf_get_tensor_offset(gctx, i);
            if (toff + ggml_nbytes(t) > data_sz) {
                if (err) *err = std::string("Truncated openWakeWord tensor: ") + tname;
                cleanup();
                return false;
            }
            t->data = base + toff;
        }
    }

    // Load 512-sample analysis window (prefer compact mel.stft_window; fallback to row 0 of mel.stft_real/imag)
    std::vector<float> win_vec;
    if (ggml_get_tensor(ctx, "mel.stft_window")) {
        if (!load_f32_tensor(ctx, "mel.stft_window", win_vec, err) || win_vec.size() != 512) {
            if (err && err->empty()) *err = "Invalid mel.stft_window size";
            cleanup();
            return false;
        }
        std::memcpy(impl_->stft_window.data(), win_vec.data(), 512 * sizeof(float));
    } else {
        std::vector<float> stft_re, stft_im;
        if (!load_f32_tensor(ctx, "mel.stft_real", stft_re, err) ||
            !load_f32_tensor(ctx, "mel.stft_imag", stft_im, err) ||
            stft_re.size() < 512 || stft_im.size() < 512) {
            cleanup();
            return false;
        }
        float max_re = 0.0f, max_im = 0.0f;
        for (int i = 0; i < 512; ++i) {
            max_re = std::max(max_re, std::fabs(stft_re[i]));
            max_im = std::max(max_im, std::fabs(stft_im[i]));
        }
        const float * src = (max_re >= max_im) ? stft_re.data() : stft_im.data();
        std::memcpy(impl_->stft_window.data(), src, 512 * sizeof(float));
    }

    if (!load_f32_tensor(ctx, "mel.filterbank", impl_->mel_fb, err) || impl_->mel_fb.size() != 257 * 32) {
        if (err && err->empty()) *err = "Invalid mel.filterbank size";
        cleanup();
        return false;
    }
    impl_->mel_fb_t.resize(32 * 257);
    for (int m = 0; m < 32; ++m) {
        int b0 = 257, b1 = 0;
        for (int b = 0; b < 257; ++b) {
            const float w = impl_->mel_fb[static_cast<size_t>(b) * 32 + m];
            impl_->mel_fb_t[static_cast<size_t>(m) * 257 + b] = w;
            if (w != 0.0f) {
                if (b < b0) b0 = b;
                b1 = b + 1;
            }
        }
        impl_->mel_b0[static_cast<size_t>(m)] = static_cast<uint16_t>(b0 < b1 ? b0 : 0);
        impl_->mel_b1[static_cast<size_t>(m)] = static_cast<uint16_t>(b0 < b1 ? b1 : 0);
    }

    // 20 sequential Conv2D layers in Google speech_embedding model: pack [Cout, K] -> [K, Cout]
    for (int i = 0; i < 20; ++i) {
        const std::string wn = "emb.conv." + std::to_string(i) + ".weight";
        const std::string bn = "emb.conv." + std::to_string(i) + ".bias";
        ggml_tensor * wt = ggml_get_tensor(ctx, wn.c_str());
        if (!wt) {
            if (err) *err = "Missing embedding conv tensor: " + wn;
            cleanup();
            return false;
        }
        auto & c = impl_->emb_convs[static_cast<size_t>(i)];
        // GGUF reversed dims: ne[0]=Cin, ne[1]=Kw, ne[2]=Kh, ne[3]=Cout
        c.cin  = static_cast<int>(wt->ne[0]);
        c.kw   = static_cast<int>(wt->ne[1]);
        c.kh   = static_cast<int>(wt->ne[2]);
        c.cout = static_cast<int>(wt->ne[3]);
        std::vector<float> raw_w;
        if (!load_f32_tensor(ctx, wn, raw_w, err) || !load_f32_tensor(ctx, bn, c.b, err)) {
            cleanup();
            return false;
        }
        const int K = c.kh * c.kw * c.cin;
        if (wake_simd_enabled() && (c.cout % 24) == 0) {
            const int n_panels = c.cout / 24;
            c.w_panels.resize(static_cast<size_t>(n_panels) * K * 24);
            for (int p = 0; p < n_panels; ++p) {
                float * dst_panel = c.w_panels.data() + static_cast<size_t>(p) * K * 24;
                for (int k = 0; k < K; ++k) {
                    for (int j = 0; j < 24; ++j) {
                        const int oc = p * 24 + j;
                        dst_panel[static_cast<size_t>(k) * 24 + j] = raw_w[static_cast<size_t>(oc) * K + k];
                    }
                }
            }
            c.w_packed.clear();
        } else {
            c.w_panels.clear();
            c.w_packed.resize(static_cast<size_t>(K) * c.cout);
            for (int oc = 0; oc < c.cout; ++oc) {
                const float * src = raw_w.data() + static_cast<size_t>(oc) * K;
                for (int k = 0; k < K; ++k) {
                    c.w_packed[static_cast<size_t>(k) * c.cout + oc] = src[k];
                }
            }
        }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        // Prepack hardware AVX-512 BF16 Pack16 weights for Conv 1..18 (Cin % 2 == 0, Kh*Kw == 3):
        // full FP32 exponent range -> 2x speed with near-bit-exact (< 0.002) score parity!
        if (i >= 1 && i <= 18 && wake_bf16_enabled() && (c.cin % 2) == 0 && (K % 2) == 0 &&
            ((c.kh == 3 && c.kw == 1) || (c.kh == 1 && c.kw == 3))) {
            const int n_blk16 = (c.cout + 15) >> 4;
            const int K2      = K >> 1;
            const size_t blk_u16 = static_cast<size_t>(K2) * 32u;
            c.w_bf16_p16.assign(static_cast<size_t>(n_blk16) * blk_u16, 0);
            for (int oc = 0; oc < c.cout; ++oc) {
                const float * src = raw_w.data() + static_cast<size_t>(oc) * K;
                const int b_idx = oc >> 4;
                const int lane  = oc & 15;
                uint16_t * pb = c.w_bf16_p16.data() + static_cast<size_t>(b_idx) * blk_u16;
                for (int kb = 0; kb < K2; ++kb) {
                    uint16_t * d2 = pb + static_cast<size_t>(kb) * 32u + static_cast<size_t>(lane) * 2u;
                    d2[0] = f32_to_bf16_rne(src[(kb << 1) + 0]);
                    d2[1] = f32_to_bf16_rne(src[(kb << 1) + 1]);
                }
            }
        }
        // Prepack opt-in per-channel symmetric INT8 Pack16 weights for Conv 1..18 (GGML_ARIFI_WAKE_VNNI=1)
        if (i >= 1 && i <= 18 && wake_vnni_enabled() && (c.cin % 4) == 0 && (K % 4) == 0 &&
            ((c.kh == 3 && c.kw == 1) || (c.kh == 1 && c.kw == 3))) {
            const int n_blk16 = (c.cout + 15) >> 4;
            const int cout16  = n_blk16 * 16;
            const int K4      = K >> 2;
            const size_t blk_bytes = static_cast<size_t>(K4) << 6;
            c.w_pack16.assign(static_cast<size_t>(n_blk16) * blk_bytes, 0);
            c.w_scale16.assign(static_cast<size_t>(cout16), 0.0f);
            c.w_sum16.assign(static_cast<size_t>(cout16), 0.0f);
            for (int oc = 0; oc < c.cout; ++oc) {
                const float * src = raw_w.data() + static_cast<size_t>(oc) * K;
                float amax = 0.0f;
                double wsum = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float av = std::fabs(src[k]);
                    if (av > amax) amax = av;
                    wsum += static_cast<double>(src[k]);
                }
                const float sc  = amax * (1.0f / 127.0f);
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                c.w_scale16[static_cast<size_t>(oc)] = sc;
                c.w_sum16[static_cast<size_t>(oc)]   = static_cast<float>(wsum);
                const int b_idx = oc >> 4;
                const int lane  = oc & 15;
                int8_t * pb = c.w_pack16.data() + static_cast<size_t>(b_idx) * blk_bytes;
                for (int kb = 0; kb < K4; ++kb) {
                    int8_t * d4 = pb + (static_cast<size_t>(kb) << 6) + (static_cast<size_t>(lane) << 2);
                    for (int j = 0; j < 4; ++j) {
                        int q = static_cast<int>(std::lrintf(src[(kb << 2) + j] * inv));
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        d4[j] = static_cast<int8_t>(q);
                    }
                }
            }
        }
#endif
    }

    const int64_t mid = gguf_find_key(gctx, "oww.models");
    if (mid < 0) {
        if (err) *err = "GGUF missing oww.models metadata array";
        cleanup();
        return false;
    }
    auto load_classifiers_into_impl = [&](gguf_context * cgctx, ggml_context * cctx, bool allow_replace, std::vector<std::string> * added) -> bool {
        const int64_t cmid = gguf_find_key(cgctx, "oww.models");
        if (cmid < 0) {
            if (err) *err = "GGUF missing oww.models metadata array";
            return false;
        }
        const size_t n_m = gguf_get_arr_n(cgctx, cmid);
        for (size_t mi = 0; mi < n_m; ++mi) {
            const std::string mname = gguf_get_arr_str(cgctx, cmid, mi);
            const std::string pfx   = "oww." + mname;

            auto get_u32 = [&](const std::string & k, uint32_t def) -> uint32_t {
                const int64_t idx = gguf_find_key(cgctx, k.c_str());
                return (idx >= 0) ? gguf_get_val_u32(cgctx, idx) : def;
            };
            auto get_f32 = [&](const std::string & k, float def) -> float {
                const int64_t idx = gguf_find_key(cgctx, k.c_str());
                return (idx >= 0) ? gguf_get_val_f32(cgctx, idx) : def;
            };
            auto get_bool = [&](const std::string & k, bool def) -> bool {
                const int64_t idx = gguf_find_key(cgctx, k.c_str());
                return (idx >= 0) ? gguf_get_val_bool(cgctx, idx) : def;
            };

            ClassifierEntry ce;
            ce.info.name          = mname;
            ce.info.phrase        = make_phrase(mname);
            ce.info.in_dim        = static_cast<int>(get_u32(pfx + ".in_dim", 1536));
            ce.info.hidden        = static_cast<int>(get_u32(pfx + ".hidden", 128));
            ce.info.has_ln        = get_bool(pfx + ".has_ln", true);
            ce.info.has_stage2    = get_bool(pfx + ".has_stage2", false);
            ce.info.stage2_hidden = static_cast<int>(get_u32(pfx + ".stage2_hidden", 64));
            ce.info.stage2_thresh = get_f32(pfx + ".stage2_thresh", 0.5f);

            ce.primary.in_dim = ce.info.in_dim;
            ce.primary.hidden = ce.info.hidden;
            ce.primary.has_ln = ce.info.has_ln;
            if (!load_f32_tensor(cctx, pfx + ".fc1.weight", ce.primary.fc1_w, err) ||
                !load_f32_tensor(cctx, pfx + ".fc1.bias",   ce.primary.fc1_b, err) ||
                !load_f32_tensor(cctx, pfx + ".fc2.weight", ce.primary.fc2_w, err) ||
                !load_f32_tensor(cctx, pfx + ".fc2.bias",   ce.primary.fc2_b, err) ||
                !load_f32_tensor(cctx, pfx + ".fc3.weight", ce.primary.fc3_w, err) ||
                !load_f32_tensor(cctx, pfx + ".fc3.bias",   ce.primary.fc3_b, err)) {
                return false;
            }
            if (ce.primary.has_ln) {
                if (!load_f32_tensor(cctx, pfx + ".ln1.weight", ce.primary.ln1_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".ln1.bias",   ce.primary.ln1_b, err) ||
                    !load_f32_tensor(cctx, pfx + ".ln2.weight", ce.primary.ln2_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".ln2.bias",   ce.primary.ln2_b, err)) {
                    return false;
                }
            }
            if (ce.info.has_stage2) {
                ce.stage2.in_dim = ce.info.in_dim;
                ce.stage2.hidden = ce.info.stage2_hidden;
                ce.stage2.has_ln = true;
                if (!load_f32_tensor(cctx, pfx + ".s2.fc1.weight", ce.stage2.fc1_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.fc1.bias",   ce.stage2.fc1_b, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.ln1.weight", ce.stage2.ln1_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.ln1.bias",   ce.stage2.ln1_b, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.fc2.weight", ce.stage2.fc2_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.fc2.bias",   ce.stage2.fc2_b, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.ln2.weight", ce.stage2.ln2_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.ln2.bias",   ce.stage2.ln2_b, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.fc3.weight", ce.stage2.fc3_w, err) ||
                    !load_f32_tensor(cctx, pfx + ".s2.fc3.bias",   ce.stage2.fc3_b, err)) {
                    return false;
                }
            }

            if (allow_replace && impl_->classifiers.count(mname)) {
                impl_->classifiers[mname] = ce;
                for (auto & info : impl_->model_infos) {
                    if (info.name == mname) { info = ce.info; break; }
                }
            } else {
                impl_->model_infos.push_back(ce.info);
                impl_->classifiers.emplace(mname, std::move(ce));
            }
            if (added) added->push_back(mname);
        }
        return true;
    };

    if (!load_classifiers_into_impl(gctx, ctx, /*allow_replace=*/false, nullptr)) {
        cleanup();
        return false;
    }

    cleanup();
    impl_->loaded = true;

    // Precompute exact zero-silence steady-state mel & embedding once (eliminates 8s cold-start work!)
    std::array<float, 1760> zeros{};
    std::array<float, 8 * 32> zmel{};
    compute_mels_1760(zeros.data(), zmel.data());
    std::memcpy(impl_->zero_mel_row.data(), zmel.data(), 32 * sizeof(float));

    std::array<float, 76 * 32> zmel_patch{};
    for (int f = 0; f < 76; ++f) {
        std::memcpy(zmel_patch.data() + static_cast<size_t>(f) * 32, impl_->zero_mel_row.data(), 32 * sizeof(float));
    }
    compute_embedding(zmel_patch.data(), impl_->zero_emb.data());

    return true;
}

bool WakeWordEngine::load_extra_classifiers(
    const std::string &        gguf_path,
    std::vector<std::string> * out_names,
    std::string *              err) {
    if (!is_loaded()) {
        if (err) *err = "Base openWakeWord backbone must be loaded before loading extra classifiers";
        return false;
    }
    platform::MappedFile mapped;
    const bool use_mmap = mapped.open(gguf_path, nullptr);
    ggml_context * ctx = nullptr;
    gguf_init_params params{/*no_alloc=*/use_mmap, &ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gctx || !ctx) {
        if (err) *err = "Failed to load extra wake classifier GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (ctx) ggml_free(ctx);
        return false;
    }
    auto cleanup = [&]() {
        gguf_free(gctx);
        ggml_free(ctx);
        mapped.close();
    };
    if (use_mmap) {
        const size_t data_off = gguf_get_data_offset(gctx);
        if (data_off >= mapped.size()) {
            if (err) *err = "Invalid GGUF data offset in extra wake classifier: " + gguf_path;
            cleanup();
            return false;
        }
        uint8_t * base = mapped.data() + data_off;
        const size_t data_sz = mapped.size() - data_off;
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(gctx, i);
            ggml_tensor * t = ggml_get_tensor(ctx, tname);
            if (!t) continue;
            const size_t toff = gguf_get_tensor_offset(gctx, i);
            if (toff + ggml_nbytes(t) > data_sz) {
                if (err) *err = std::string("Truncated extra wake classifier tensor: ") + tname;
                cleanup();
                return false;
            }
            t->data = base + toff;
        }
    }

    const int64_t cmid = gguf_find_key(gctx, "oww.models");
    if (cmid < 0) {
        if (err) *err = "Extra wake GGUF missing oww.models metadata array: " + gguf_path;
        cleanup();
        return false;
    }
    const size_t n_m = gguf_get_arr_n(gctx, cmid);
    if (n_m == 0) {
        if (err) *err = "Extra wake GGUF contains 0 models: " + gguf_path;
        cleanup();
        return false;
    }
    for (size_t mi = 0; mi < n_m; ++mi) {
        const std::string mname = gguf_get_arr_str(gctx, cmid, mi);
        const std::string pfx   = "oww." + mname;
        auto get_u32 = [&](const std::string & k, uint32_t def) -> uint32_t {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_u32(gctx, idx) : def;
        };
        auto get_f32 = [&](const std::string & k, float def) -> float {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_f32(gctx, idx) : def;
        };
        auto get_bool = [&](const std::string & k, bool def) -> bool {
            const int64_t idx = gguf_find_key(gctx, k.c_str());
            return (idx >= 0) ? gguf_get_val_bool(gctx, idx) : def;
        };

        ClassifierEntry ce;
        ce.info.name          = mname;
        ce.info.phrase        = make_phrase(mname);
        ce.info.in_dim        = static_cast<int>(get_u32(pfx + ".in_dim", 1536));
        ce.info.hidden        = static_cast<int>(get_u32(pfx + ".hidden", 128));
        ce.info.has_ln        = get_bool(pfx + ".has_ln", true);
        ce.info.has_stage2    = get_bool(pfx + ".has_stage2", false);
        ce.info.stage2_hidden = static_cast<int>(get_u32(pfx + ".stage2_hidden", 64));
        ce.info.stage2_thresh = get_f32(pfx + ".stage2_thresh", 0.5f);

        ce.primary.in_dim = ce.info.in_dim;
        ce.primary.hidden = ce.info.hidden;
        ce.primary.has_ln = ce.info.has_ln;
        if (!load_f32_tensor(ctx, pfx + ".fc1.weight", ce.primary.fc1_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc1.bias",   ce.primary.fc1_b, err) ||
            !load_f32_tensor(ctx, pfx + ".fc2.weight", ce.primary.fc2_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc2.bias",   ce.primary.fc2_b, err) ||
            !load_f32_tensor(ctx, pfx + ".fc3.weight", ce.primary.fc3_w, err) ||
            !load_f32_tensor(ctx, pfx + ".fc3.bias",   ce.primary.fc3_b, err)) {
            cleanup();
            return false;
        }
        if (ce.primary.has_ln) {
            if (!load_f32_tensor(ctx, pfx + ".ln1.weight", ce.primary.ln1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".ln1.bias",   ce.primary.ln1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".ln2.weight", ce.primary.ln2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".ln2.bias",   ce.primary.ln2_b, err)) {
                cleanup();
                return false;
            }
        }
        if (ce.info.has_stage2) {
            ce.stage2.in_dim = ce.info.in_dim;
            ce.stage2.hidden = ce.info.stage2_hidden;
            ce.stage2.has_ln = true;
            if (!load_f32_tensor(ctx, pfx + ".s2.fc1.weight", ce.stage2.fc1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc1.bias",   ce.stage2.fc1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln1.weight", ce.stage2.ln1_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln1.bias",   ce.stage2.ln1_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc2.weight", ce.stage2.fc2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc2.bias",   ce.stage2.fc2_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln2.weight", ce.stage2.ln2_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.ln2.bias",   ce.stage2.ln2_b, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc3.weight", ce.stage2.fc3_w, err) ||
                !load_f32_tensor(ctx, pfx + ".s2.fc3.bias",   ce.stage2.fc3_b, err)) {
                cleanup();
                return false;
            }
        }

        if (impl_->classifiers.count(mname)) {
            impl_->classifiers[mname] = ce;
            for (auto & info : impl_->model_infos) {
                if (info.name == mname) { info = ce.info; break; }
            }
        } else {
            impl_->model_infos.push_back(ce.info);
            impl_->classifiers.emplace(mname, std::move(ce));
        }
        if (out_names) out_names->push_back(mname);
    }

    cleanup();
    return true;
}

void WakeWordEngine::compute_mels_1760(const float * samples_1760, float * out_8x32) const {
    // 1760 samples, kernel 512, stride 160 -> 8 frames via exact 512-pt windowed RFFT (50x faster than direct DFT!)
    constexpr int n_frames = 8;
    constexpr int n_bins   = 257;
    constexpr int k_len    = 512;
    constexpr int stride   = 160;
    constexpr int n_mels   = 32;
    constexpr float kLog10Factor = 10.0f * 0.4342944622039795f;

    alignas(64) float win_frame[k_len];
    alignas(64) float power[n_bins];
    float max_db = -1e30f;

    const float * win = impl_->stft_window.data();
    const float * fbt = impl_->mel_fb_t.data();

    for (int f = 0; f < n_frames; ++f) {
        const float * frame = samples_1760 + f * stride;
        for (int k = 0; k < k_len; ++k) {
            win_frame[k] = frame[k] * win[k];
        }
        rfft512_power(win_frame, power);

        float * mel_row = out_8x32 + f * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const float * fb_row = fbt + static_cast<size_t>(m) * n_bins;
            const int b0 = impl_->mel_b0[static_cast<size_t>(m)];
            const int b1 = impl_->mel_b1[static_cast<size_t>(m)];
            float acc = 0.0f;
            for (int b = b0; b < b1; ++b) {
                acc += power[b] * fb_row[b];
            }
            const float db = std::log(std::max(acc, 1e-10f)) * kLog10Factor;
            mel_row[m] = db;
            if (db > max_db) max_db = db;
        }
    }

    const float floor_db = max_db - 80.0f;
    for (int i = 0; i < n_frames * n_mels; ++i) {
        const float clamped = std::max(out_8x32[i], floor_db);
        // openWakeWord mel transform: (mels / 10) + 2
        out_8x32[i] = (clamped * 0.1f) + 2.0f;
    }
}

void WakeWordEngine::compute_embedding(const float * mel_76x32, float * out_96) const {
    // Reused thread-local scratch buffers (zero per-frame heap allocations!)
    // Max activation size: 74 * 32 * 24 = 56,832 floats (222 KB)
    // Max im2col size:     74 * 32 * 72 = 170,496 floats (666 KB)
    struct EmbScratch {
        std::vector<float>    a;
        std::vector<float>    b;
        std::vector<float>    col;
        std::vector<uint16_t> bf_in;
        std::vector<uint16_t> bf_pad;
        std::vector<uint8_t>  u8_in;
        std::vector<uint8_t>  u8_pad;
        EmbScratch() : a(65536, 0.0f), b(65536, 0.0f), col(196608, 0.0f),
                       bf_in(65536, 0), bf_pad(65536, 0), u8_in(65536, 0), u8_pad(65536, 0) {}
    };
    thread_local EmbScratch sc;

    // Op 0: PAD width by (1, 1): [76, 32, 1] -> [76, 34, 1]
    int H = 76, W = 34, C = 1;
    std::memset(sc.a.data(), 0, static_cast<size_t>(H * W) * sizeof(float));
    for (int y = 0; y < 76; ++y) {
        std::memcpy(sc.a.data() + y * 34 + 1, mel_76x32 + y * 32, 32 * sizeof(float));
    }

    float * cur = sc.a.data();
    float * nxt = sc.b.data();

    auto run_conv = [&](int idx, bool pad_same, bool act) {
        const auto & c = impl_->emb_convs[static_cast<size_t>(idx)];
        int oh = 0, ow = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        if (!c.w_bf16_p16.empty() &&
            ((c.kh == 3 && c.kw == 1 && !pad_same) || (c.kh == 1 && c.kw == 3 && pad_same))) {
            conv2d_nhwc_bf16_avx512(
                cur, H, W, C,
                c.w_bf16_p16.data(), c.b.data(),
                c.cout, c.kh, c.kw, pad_same, act,
                sc.bf_in.data(), sc.bf_pad.data(), nxt, oh, ow);
        } else if (!c.w_pack16.empty() &&
            ((c.kh == 3 && c.kw == 1 && !pad_same) || (c.kh == 1 && c.kw == 3 && pad_same))) {
            conv2d_nhwc_vnni_avx512(
                cur, H, W, C,
                c.w_pack16.data(), c.w_scale16.data(), c.w_sum16.data(), c.b.data(),
                c.cout, c.kh, c.kw, pad_same, act,
                sc.u8_in.data(), sc.u8_pad.data(), nxt, oh, ow);
        } else
#endif
        if (!c.w_panels.empty()) {
            conv2d_nhwc_panels24(cur, H, W, C, c.w_panels.data(), c.b.data(), c.cout, c.kh, c.kw, pad_same, act, sc.col.data(), nxt, oh, ow);
        } else {
            conv2d_nhwc_fast(cur, H, W, C, c.w_packed.data(), c.b.data(), c.cout, c.kh, c.kw, pad_same, act, sc.col.data(), nxt, oh, ow);
        }
        H = oh;
        W = ow;
        C = c.cout;
        std::swap(cur, nxt);
    };

    auto run_pool = [&](int kh, int kw, int sh, int sw) {
        int oh = 0, ow = 0;
        maxpool2d_nhwc(cur, H, W, C, kh, kw, sh, sw, nxt, oh, ow);
        H = oh;
        W = ow;
        std::swap(cur, nxt);
    };

    // Stem + Block 1 (24 ch)
    run_conv(0, false, true);  // [74, 32, 24]
    run_conv(1, true,  true);  // [74, 32, 24]
    run_conv(2, false, true);  // [72, 32, 24]
    run_pool(2, 2, 2, 2);      // [36, 16, 24]

    // Block 2 (48 ch)
    run_conv(3, true,  true);  // [36, 16, 48]
    run_conv(4, false, true);  // [34, 16, 48]
    run_conv(5, true,  true);  // [34, 16, 48]
    run_conv(6, false, true);  // [32, 16, 48]
    run_pool(1, 2, 1, 2);      // [32, 8, 48]

    // Block 3 (72 ch)
    run_conv(7,  true,  true); // [32, 8, 72]
    run_conv(8,  false, true); // [30, 8, 72]
    run_conv(9,  true,  true); // [30, 8, 72]
    run_conv(10, false, true); // [28, 8, 72]
    run_pool(2, 2, 2, 2);      // [14, 4, 72]

    // Block 4 (96 ch)
    run_conv(11, true,  true); // [14, 4, 96]
    run_conv(12, false, true); // [12, 4, 96]
    run_conv(13, true,  true); // [12, 4, 96]
    run_conv(14, false, true); // [10, 4, 96]
    run_pool(1, 2, 1, 2);      // [10, 2, 96]

    // Block 5 (96 ch)
    run_conv(15, true,  true); // [10, 2, 96]
    run_conv(16, false, true); // [8, 2, 96]
    run_conv(17, true,  true); // [8, 2, 96]
    run_conv(18, false, true); // [6, 2, 96]
    run_pool(2, 2, 2, 2);      // [3, 1, 96]

    // Head Conv19 (no activation): [3, 1, 96] -> [1, 1, 96]
    run_conv(19, false, false);
    std::memcpy(out_96, cur, 96 * sizeof(float));
}

float WakeWordEngine::classify(const std::string & model_name, const float * emb_16x96) const {
    auto it = impl_->classifiers.find(model_name);
    if (it == impl_->classifiers.end()) return 0.0f;
    const auto & ce = it->second;
    const float p1  = ce.primary.run(emb_16x96);
    if (ce.info.has_stage2 && p1 >= ce.info.stage2_thresh) {
        return ce.stage2.run(emb_16x96);
    }
    return p1;
}

std::vector<float> WakeWordEngine::extract_embeddings_16k(std::span<const int16_t> pcm16) const {
    if (!is_loaded() || pcm16.empty()) return {};
    WakeWordSession::FeaturePipe pipe;
    pipe.reset(*this);
    std::vector<float> flat;
    std::vector<std::array<float, 96>> embs;
    flat.reserve((pcm16.size() / 1280 + 2) * 96);
    for (size_t off = 0; off < pcm16.size(); off += 1280) {
        const size_t n = std::min<size_t>(1280, pcm16.size() - off);
        embs.clear();
        pipe.push(*this, pcm16.subspan(off, n), embs);
        for (const auto & e : embs) {
            flat.insert(flat.end(), e.begin(), e.end());
        }
    }
    return flat;
}

float WakeWordEngine::scan_clip_peak(
    const std::string &      model_name,
    std::span<const int16_t> pcm16,
    bool                     with_room_noise_filter) const {
    WakeWordSession::Config cfg;
    cfg.threshold          = 2.0f; // observe peak without clamping
    cfg.filtered_threshold = 2.0f;
    cfg.enable_room_filter = with_room_noise_filter;
    WakeWordSession sess(*this, {model_name}, cfg);
    for (size_t off = 0; off < pcm16.size(); off += 1280) {
        const size_t n = std::min<size_t>(1280, pcm16.size() - off);
        (void) sess.process(pcm16.subspan(off, n));
    }
    return sess.peak_score(model_name);
}

float WakeWordEngine::scan_clip_peak_dpdfnet(
    const std::string &      model_name,
    std::span<const int16_t> pcm16,
    const DpdfNetModel *     dpdfnet_model,
    float                    dpdfnet_blend,
    bool                     keep_room_filter,
    bool                     enable_agc) const {
    WakeWordSession::Config cfg;
    cfg.threshold                     = 2.0f;
    cfg.filtered_threshold            = 2.0f;
    cfg.dpdfnet_threshold             = 2.0f;
    cfg.enable_room_filter            = keep_room_filter;
    cfg.dpdfnet_model                 = dpdfnet_model;
    cfg.dpdfnet_blend                 = dpdfnet_blend;
    cfg.keep_room_filter_with_dpdfnet = keep_room_filter;
    cfg.dpdfnet_agc                   = enable_agc;
    WakeWordSession sess(*this, {model_name}, cfg);
    for (size_t off = 0; off < pcm16.size(); off += 1280) {
        const size_t n = std::min<size_t>(1280, pcm16.size() - off);
        (void) sess.process(pcm16.subspan(off, n));
    }
    return sess.peak_score(model_name);
}

// ============================================================================
// WakeWordSession
// ============================================================================

static bool wake_silence_gate_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_ARIFI_WAKE_SILENCE_GATE");
        if (!env || env[0] == '\0') return true;
        return env[0] != '0';
    }();
    return enabled;
}

WakeWordSession::FeaturePipe::FeaturePipe()
    : audio(kMaxSamples, 0.0f), mels(kMaxMels * 32, 0.0f) {}

void WakeWordSession::FeaturePipe::reset(const WakeWordEngine & eng) {
    std::fill(audio.begin(), audio.end(), 0.0f);
    audio_pos = 0;
    // Exact mathematical equivalence to pyopen_wakeword's AUTOFILL_SECONDS = 8:
    // After 99 pure-zero windows, 72 zero-mel frames remain queued and the next real
    // 1280-sample push forms window [1280 zeros | 480 real] -> new_audio = 1280 + 1280 = 2560!
    new_audio = kChunkSamples;
    const float * zmel = eng.impl_->zero_mel_row.data();
    for (size_t f = 0; f < kMaxMels; ++f) {
        std::memcpy(mels.data() + f * 32, zmel, 32 * sizeof(float));
    }
    new_mels      = 72;
    zero_chunks   = 10;
    quiet_chunks  = 0;
    has_quiet_emb = false;
}

void WakeWordSession::FeaturePipe::drain_audio(
    const WakeWordEngine &               eng,
    std::vector<std::array<float, 96>> & out_embs) {
    const bool sil_gate = wake_silence_gate_enabled();
    alignas(64) float win_tmp[kMelSamples];
    float mel_chunk[8 * 32];
    while (new_audio >= kMelSamples) {
        const size_t start = (audio_pos + kMaxSamples - new_audio) % kMaxSamples;
        const float * wptr = nullptr;
        if (start + kMelSamples <= kMaxSamples) {
            wptr = audio.data() + start;
        } else {
            const size_t first = kMaxSamples - start;
            std::memcpy(win_tmp, audio.data() + start, first * sizeof(float));
            std::memcpy(win_tmp + first, audio.data(), (kMelSamples - first) * sizeof(float));
            wptr = win_tmp;
        }
        new_audio = (new_audio >= kChunkSamples) ? (new_audio - kChunkSamples) : 0;

        float peak_abs = 0.0f;
        if (sil_gate) {
            for (size_t i = 0; i < kMelSamples; ++i) {
                const float a = std::fabs(wptr[i]);
                if (a > peak_abs) peak_abs = a;
            }
        }
        // < -62.7 dBFS peak in int16 scale (+20 dB quieter than -24 dB far-field whispers)
        const bool is_exact_zero = sil_gate && (peak_abs == 0.0f);
        const bool is_quiet      = sil_gate && (peak_abs < 24.0f);

        if (is_exact_zero) {
            if (zero_chunks < 16) ++zero_chunks;
            quiet_chunks  = 0;
            has_quiet_emb = false;
        } else if (is_quiet) {
            zero_chunks = 0;
            if (quiet_chunks < 16) ++quiet_chunks;
        } else {
            zero_chunks   = 0;
            quiet_chunks  = 0;
            has_quiet_emb = false;
        }

        if (is_exact_zero && zero_chunks >= 10) {
            const float * zmel = eng.impl_->zero_mel_row.data();
            std::memmove(mels.data(), mels.data() + 8 * 32, (kMaxMels - 8) * 32 * sizeof(float));
            for (size_t f = 0; f < 8; ++f) {
                std::memcpy(mels.data() + (kMaxMels - 8 + f) * 32, zmel, 32 * sizeof(float));
            }
        } else {
            // Always update exact 8-frame mel history (0.015 ms) so speech onset is 100% bit-exact.
            eng.compute_mels_1760(wptr, mel_chunk);
            std::memmove(mels.data(), mels.data() + 8 * 32, (kMaxMels - 8) * 32 * sizeof(float));
            std::memcpy(mels.data() + (kMaxMels - 8) * 32, mel_chunk, 8 * 32 * sizeof(float));
        }
        new_mels = std::min(kMaxMels, new_mels + 8);

        while (new_mels >= kEmbFrames) {
            const size_t mstart = kMaxMels - new_mels;
            if (is_exact_zero && zero_chunks >= 10) {
                out_embs.push_back(eng.impl_->zero_emb);
            } else if (is_quiet && quiet_chunks >= 10) {
                if (!has_quiet_emb) {
                    eng.compute_embedding(mels.data() + mstart * 32, quiet_emb.data());
                    has_quiet_emb = true;
                }
                out_embs.push_back(quiet_emb);
            } else {
                std::array<float, 96> emb{};
                eng.compute_embedding(mels.data() + mstart * 32, emb.data());
                out_embs.push_back(emb);
            }
            new_mels = (new_mels >= kEmbStep) ? (new_mels - kEmbStep) : 0;
        }
    }
}

void WakeWordSession::FeaturePipe::push(
    const WakeWordEngine &               eng,
    std::span<const int16_t>             pcm16,
    std::vector<std::array<float, 96>> & out_embs) {
    if (pcm16.empty()) return;
    const size_t n = std::min(pcm16.size(), kMaxSamples);
    const size_t src_off = pcm16.size() - n;
    const size_t first = std::min(n, kMaxSamples - audio_pos);
    for (size_t i = 0; i < first; ++i) {
        audio[audio_pos + i] = static_cast<float>(pcm16[src_off + i]);
    }
    for (size_t i = first; i < n; ++i) {
        audio[i - first] = static_cast<float>(pcm16[src_off + i]);
    }
    audio_pos = (audio_pos + n) % kMaxSamples;
    new_audio = std::min(kMaxSamples, new_audio + n);
    drain_audio(eng, out_embs);
}

void WakeWordSession::FeaturePipe::push_f32(
    const WakeWordEngine &               eng,
    std::span<const float>               audio_f32,
    std::vector<std::array<float, 96>> & out_embs) {
    if (audio_f32.empty()) return;
    const size_t n = std::min(audio_f32.size(), kMaxSamples);
    const size_t src_off = audio_f32.size() - n;
    const size_t first = std::min(n, kMaxSamples - audio_pos);
    for (size_t i = 0; i < first; ++i) {
        audio[audio_pos + i] = std::clamp(audio_f32[src_off + i] * 32767.0f, -32768.0f, 32767.0f);
    }
    for (size_t i = first; i < n; ++i) {
        audio[i - first] = std::clamp(audio_f32[src_off + i] * 32767.0f, -32768.0f, 32767.0f);
    }
    audio_pos = (audio_pos + n) % kMaxSamples;
    new_audio = std::min(kMaxSamples, new_audio + n);
    drain_audio(eng, out_embs);
}

WakeWordSession::WakeWordSession(const WakeWordEngine & engine, std::vector<std::string> model_names, Config cfg)
    : engine_(engine), cfg_(cfg) {
    constexpr size_t kMaxEmb = 16;
    if (cfg_.dpdfnet_model != nullptr &&
        cfg_.dpdfnet_model->is_loaded() &&
        cfg_.dpdfnet_model->config().sample_rate == 16000) {
        dpdf_state_ = cfg_.dpdfnet_model->make_state();
        bool want_mmse = cfg_.dpdfnet_mmse_pre;
        if (const char * env_mmse = std::getenv("GGML_ARIFI_WAKE_MMSE_PRE")) {
            if (env_mmse[0] == '0') want_mmse = false;
            else if (env_mmse[0] == '1') want_mmse = true;
        }
        if (want_mmse) {
            dsp::MmseLsaConfig mcfg;
            mcfg.sample_rate        = 16000;
            mcfg.max_attenuation_db = cfg_.dpdfnet_mmse_max_atten_db;
            dpdf_mmse_pre_ = std::make_unique<dsp::MmseLsaDenoiser>(mcfg);
        }
    }
    if (const char * env_blend = std::getenv("GGML_ARIFI_WAKE_DENOISE_BLEND")) {
        const float b = std::strtof(env_blend, nullptr);
        if (std::isfinite(b)) cfg_.dpdfnet_blend = std::clamp(b, 0.0f, 1.0f);
    }
    dpdf_agc_active_ = cfg_.dpdfnet_agc;
    if (const char * env_agc = std::getenv("GGML_ARIFI_WAKE_AGC")) {
        if (env_agc[0] == '0') dpdf_agc_active_ = false;
        else if (env_agc[0] == '1') dpdf_agc_active_ = true;
    }
    half_step_active_ = cfg_.half_step_phase;
    if (const char * env_hs = std::getenv("GGML_ARIFI_WAKE_HALFSTEP")) {
        if (env_hs[0] == '0') half_step_active_ = false;
        else if (env_hs[0] == '1') half_step_active_ = true;
    }
    {
        dsp::AgcConfig acfg;
        acfg.sample_rate      = 16000;
        acfg.target_rms_db    = cfg_.dpdfnet_agc_target_db;
        acfg.max_gain_db      = cfg_.dpdfnet_agc_max_gain_db;
        acfg.min_speech_db    = cfg_.dpdfnet_agc_min_speech_db;
        acfg.speech_margin_db = cfg_.dpdfnet_agc_speech_margin_db;
        dpdf_agc_.set_config(acfg);
    }
    for (const auto & nm : model_names) {
        if (!engine_.has_model(nm)) continue;
        DetectorState ds;
        ds.name      = nm;
        ds.embs_raw.assign(kMaxEmb * 96, 0.0f);
        ds.embs_raw_h.assign(kMaxEmb * 96, 0.0f);
        ds.embs_flt.assign(kMaxEmb * 96, 0.0f);
        ds.embs_dpdf.assign(kMaxEmb * 96, 0.0f);
        ds.embs_dpdf_h.assign(kMaxEmb * 96, 0.0f);
        ds.trig_raw    = cfg_.trigger_level;
        ds.trig_raw_h  = cfg_.trigger_level;
        ds.trig_flt    = cfg_.trigger_level;
        ds.trig_dpdf   = cfg_.trigger_level;
        ds.trig_dpdf_h = cfg_.trigger_level;
        detectors_.push_back(std::move(ds));
    }
    reset();
}

void WakeWordSession::reset() {
    constexpr size_t kMaxEmb = 16;
    pipe_raw_.reset(engine_);
    pipe_raw_half_.reset(engine_);
    pipe_flt_.reset(engine_);
    pipe_dpdf_.reset(engine_);
    pipe_dpdf_half_.reset(engine_);
    if (half_step_active_) {
        static const std::array<int16_t, 640> kZeroHalfPcm{};
        static const std::array<float, 640>   kZeroHalfF32{};
        std::vector<std::array<float, 96>> dummy;
        pipe_raw_half_.push(engine_, kZeroHalfPcm, dummy);
        if (dpdf_state_) {
            pipe_dpdf_half_.push_f32(engine_, kZeroHalfF32, dummy);
        }
    }
    room_filter_.reset();
    if (dpdf_state_ && cfg_.dpdfnet_model) {
        cfg_.dpdfnet_model->stream_reset(*dpdf_state_, 16000);
    }
    if (dpdf_mmse_pre_) {
        dpdf_mmse_pre_->reset();
    }
    dpdf_agc_.reset();
    if (dpdf_state_) {
        dpdf_clean_ring_.assign(FeaturePipe::kMaxSamples, 0.0f);
    } else {
        dpdf_clean_ring_.clear();
    }
    dpdf_clean_pos_     = 0;
    audio_ms_           = 0;
    total_samples_      = 0;
    total_dpdf_samples_ = 0;
    const float * zemb = engine_.impl_->zero_emb.data();
    for (auto & d : detectors_) {
        for (size_t i = 0; i < kMaxEmb; ++i) {
            std::memcpy(d.embs_raw.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_raw_h.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_flt.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_dpdf.data() + i * 96, zemb, 96 * sizeof(float));
            std::memcpy(d.embs_dpdf_h.data() + i * 96, zemb, 96 * sizeof(float));
        }
        // 15 pre-warmed silence embeddings so the very first real embedding evaluates window [15 zeros + 1 real]!
        d.new_raw      = 15;
        d.new_raw_h    = 15;
        d.new_flt      = 15;
        d.new_dpdf     = 15;
        d.new_dpdf_h   = 15;
        d.trig_raw     = cfg_.trigger_level;
        d.trig_raw_h   = cfg_.trigger_level;
        d.trig_flt     = cfg_.trigger_level;
        d.trig_dpdf    = cfg_.trigger_level;
        d.trig_dpdf_h  = cfg_.trigger_level;
        d.last_trig_ms          = -1000000;
        d.last_nm_ms            = -1000000;
        d.peak                  = 0.0f;
        d.pending_hit           = false;
        d.pending_prob          = 0.0f;
        d.pending_ts_ms         = 0;
        d.pending_from_flt      = false;
        d.pending_from_dpdf     = false;
        d.pending_frames_waited = 0;
        d.pending_drop_frames   = 0;
        d.nm_pending            = false;
        d.nm_prob               = 0.0f;
        d.nm_ts_ms              = 0;
        d.nm_from_flt           = false;
        d.nm_from_dpdf          = false;
        d.nm_frames_waited      = 0;
        d.nm_drop_frames        = 0;
    }
}

void WakeWordSession::clear_refractory(const std::string & model_name) {
    for (auto & d : detectors_) {
        if (d.name == model_name) {
            d.last_trig_ms          = -1000000;
            d.pending_hit           = false;
            d.pending_prob          = 0.0f;
            d.pending_frames_waited = 0;
            d.pending_drop_frames   = 0;
        }
    }
}

void WakeWordSession::mark_triggered(const std::string & model_name) {
    for (auto & d : detectors_) {
        if (d.name == model_name) {
            d.last_trig_ms          = audio_ms_;
            d.last_nm_ms            = audio_ms_;
            d.pending_hit           = false;
            d.pending_prob          = 0.0f;
            d.pending_frames_waited = 0;
            d.pending_drop_frames   = 0;
            d.nm_pending            = false;
            d.nm_prob               = 0.0f;
            d.nm_frames_waited      = 0;
            d.nm_drop_frames        = 0;
        }
    }
}

std::vector<WakeWordDetection> WakeWordSession::process(
    std::span<const int16_t> pcm16,
    float                    dynamic_threshold_floor) {
    std::vector<WakeWordDetection> hits;
    if (pcm16.empty() || detectors_.empty()) return hits;

    constexpr size_t kMaxEmb = 16;
    constexpr size_t kWin    = 16;
    const int64_t refrac_ms  = static_cast<int64_t>(cfg_.refractory_seconds * 1000.0f);
    const int64_t nm_cd_ms   = static_cast<int64_t>(std::max(0.2f, cfg_.nearmiss_cooldown_s) * 1000.0f);

    enum class Branch { Raw, RawHalf, RoomFlt, DpdfNet, DpdfNetHalf };

    struct ChunkBest {
        bool    triggered    = false;
        float   prob         = 0.0f;
        int64_t ts_ms        = 0;
        bool    from_flt     = false;
        bool    from_dpdf    = false;
        bool    nm_triggered = false;
        float   nm_prob      = 0.0f;
        int64_t nm_ts_ms     = 0;
        bool    nm_from_flt  = false;
        bool    nm_from_dpdf = false;
        int     embs_seen    = 0;
    };
    std::vector<ChunkBest> best(detectors_.size());

    auto eval_embs = [&](const std::vector<std::array<float, 96>> & embs, Branch branch) {
        const bool is_raw  = (branch == Branch::Raw || branch == Branch::RawHalf);
        const bool is_dpdf = (branch == Branch::DpdfNet || branch == Branch::DpdfNetHalf);
        const float base_thresh = is_raw
            ? cfg_.threshold
            : (is_dpdf ? cfg_.dpdfnet_threshold : cfg_.filtered_threshold);
        const float eff_thresh = std::max(base_thresh, dynamic_threshold_floor);
        const float nm_thresh  = (cfg_.nearmiss_threshold > 0.0f)
            ? std::max(cfg_.nearmiss_threshold, dynamic_threshold_floor * 0.65f)
            : 2.0f;
        const int64_t lag_ms = (branch == Branch::Raw) ? 0
            : (branch == Branch::RawHalf) ? 40
            : (branch == Branch::DpdfNet) ? 50
            : (branch == Branch::DpdfNetHalf) ? 90 : 20;
        for (const auto & e : embs) {
            for (size_t di = 0; di < detectors_.size(); ++di) {
                auto & d = detectors_[di];
                auto & buf = (branch == Branch::Raw) ? d.embs_raw
                    : (branch == Branch::RawHalf) ? d.embs_raw_h
                    : (branch == Branch::DpdfNet) ? d.embs_dpdf
                    : (branch == Branch::DpdfNetHalf) ? d.embs_dpdf_h : d.embs_flt;
                auto & n_new = (branch == Branch::Raw) ? d.new_raw
                    : (branch == Branch::RawHalf) ? d.new_raw_h
                    : (branch == Branch::DpdfNet) ? d.new_dpdf
                    : (branch == Branch::DpdfNetHalf) ? d.new_dpdf_h : d.new_flt;
                auto & t_left = (branch == Branch::Raw) ? d.trig_raw
                    : (branch == Branch::RawHalf) ? d.trig_raw_h
                    : (branch == Branch::DpdfNet) ? d.trig_dpdf
                    : (branch == Branch::DpdfNetHalf) ? d.trig_dpdf_h : d.trig_flt;

                std::memmove(buf.data(), buf.data() + 96, (kMaxEmb - 1) * 96 * sizeof(float));
                std::memcpy(buf.data() + (kMaxEmb - 1) * 96, e.data(), 96 * sizeof(float));
                n_new = std::min(kMaxEmb, n_new + 1);

                while (n_new >= kWin) {
                    const size_t start = kMaxEmb - n_new;
                    const float prob   = engine_.classify(d.name, buf.data() + start * 96);
                    n_new = (n_new > 0) ? (n_new - 1) : 0;
                    if (prob > d.peak) d.peak = prob;
                    if (branch == Branch::Raw) best[di].embs_seen += 1;

                    const bool in_refrac = (audio_ms_ - d.last_trig_ms) < refrac_ms;
                    if (!in_refrac && prob > eff_thresh) {
                        --t_left;
                        if (t_left <= 0) {
                            t_left = cfg_.trigger_level;
                            if (!best[di].triggered || prob > best[di].prob) {
                                best[di].triggered = true;
                                best[di].prob      = prob;
                                best[di].ts_ms     = std::max<int64_t>(0, audio_ms_ - lag_ms);
                                best[di].from_flt  = !is_raw;
                                best[di].from_dpdf = is_dpdf;
                            }
                        }
                    } else if (!in_refrac && cfg_.nearmiss_threshold > 0.0f &&
                               (audio_ms_ - d.last_nm_ms) >= nm_cd_ms &&
                               prob >= nm_thresh && prob <= eff_thresh) {
                        if (!best[di].nm_triggered || prob > best[di].nm_prob) {
                            best[di].nm_triggered = true;
                            best[di].nm_prob      = prob;
                            best[di].nm_ts_ms     = std::max<int64_t>(0, audio_ms_ - lag_ms);
                            best[di].nm_from_flt  = !is_raw;
                            best[di].nm_from_dpdf = is_dpdf;
                        }
                    }
                }
            }
        }
    };

    std::vector<std::array<float, 96>> embs_raw;
    embs_raw.reserve(2);
    pipe_raw_.push(engine_, pcm16, embs_raw);
    eval_embs(embs_raw, Branch::Raw);
    if (half_step_active_) {
        std::vector<std::array<float, 96>> embs_raw_h;
        embs_raw_h.reserve(2);
        pipe_raw_half_.push(engine_, pcm16, embs_raw_h);
        eval_embs(embs_raw_h, Branch::RawHalf);
    }

    if (dpdf_state_ && cfg_.dpdfnet_model) {
        std::vector<int16_t> mmse_pcm16;
        std::span<const int16_t> dpdf_in = pcm16;
        if (dpdf_mmse_pre_) {
            mmse_pcm16 = dpdf_mmse_pre_->process_pcm16(pcm16);
            dpdf_in = mmse_pcm16;
        }
        auto clean_f32 = dpdf_in.empty()
            ? std::vector<float>{}
            : cfg_.dpdfnet_model->stream_push_and_pop_f32(dpdf_in, *dpdf_state_, cfg_.dpdfnet_blend);
        if (!clean_f32.empty()) {
            // Preserve linear pre-AGC DPDFNet audio in dpdf_clean_ring_ for Stage-2 STT / WeSpeaker / VAD-SPOTTER
            // (Cohere Conformer uses per-utterance CMVN and suffers onset pumping if fed dynamic-AGC audio).
            if (!dpdf_clean_ring_.empty()) {
                const size_t cap = dpdf_clean_ring_.size();
                size_t rem = clean_f32.size();
                const float * src = clean_f32.data();
                while (rem > 0) {
                    const size_t n = std::min(rem, cap - dpdf_clean_pos_);
                    std::memcpy(dpdf_clean_ring_.data() + dpdf_clean_pos_, src, n * sizeof(float));
                    dpdf_clean_pos_ = (dpdf_clean_pos_ + n) % cap;
                    src += n;
                    rem -= n;
                }
            }
            if (dpdf_agc_active_) {
                dpdf_agc_.process_inplace(clean_f32);
            }
            total_dpdf_samples_ += clean_f32.size();
            std::vector<std::array<float, 96>> embs_dpdf;
            embs_dpdf.reserve(2);
            pipe_dpdf_.push_f32(engine_, clean_f32, embs_dpdf);
            eval_embs(embs_dpdf, Branch::DpdfNet);
            if (half_step_active_) {
                std::vector<std::array<float, 96>> embs_dpdf_h;
                embs_dpdf_h.reserve(2);
                pipe_dpdf_half_.push_f32(engine_, clean_f32, embs_dpdf_h);
                eval_embs(embs_dpdf_h, Branch::DpdfNetHalf);
            }
        }
    }

    if (cfg_.enable_room_filter && (!dpdf_state_ || cfg_.keep_room_filter_with_dpdfnet)) {
        auto flt_pcm = room_filter_.process(pcm16);
        if (!flt_pcm.empty()) {
            std::vector<std::array<float, 96>> embs_flt;
            embs_flt.reserve(2);
            pipe_flt_.push(engine_, flt_pcm, embs_flt);
            eval_embs(embs_flt, Branch::RoomFlt);
        }
    }

    // Resolve rising-edge peak settling (normal hits take absolute priority over near-miss checks)
    const float strong_thresh = std::max(cfg_.peak_settle_strong, dynamic_threshold_floor);
    for (size_t di = 0; di < detectors_.size(); ++di) {
        auto & d = detectors_[di];
        const auto & b = best[di];
        const bool in_refrac = (audio_ms_ - d.last_trig_ms) < refrac_ms;
        if (in_refrac) {
            d.pending_hit = false;
            d.nm_pending  = false;
            continue;
        }
        auto emit_det = [&](float prob, int64_t ts_ms, bool from_flt, bool from_dpdf, bool is_nm) {
            if (is_nm) {
                d.last_nm_ms       = audio_ms_;
                d.nm_pending       = false;
                d.nm_prob          = 0.0f;
                d.nm_frames_waited = 0;
                d.nm_drop_frames   = 0;
            } else {
                d.last_trig_ms          = audio_ms_;
                d.last_nm_ms            = audio_ms_;
                d.pending_hit           = false;
                d.pending_prob          = 0.0f;
                d.pending_frames_waited = 0;
                d.pending_drop_frames   = 0;
                d.nm_pending            = false;
                d.nm_prob               = 0.0f;
                d.nm_frames_waited      = 0;
                d.nm_drop_frames        = 0;
            }
            WakeWordDetection det;
            det.model           = d.name;
            det.probability     = prob;
            det.timestamp_ms    = ts_ms;
            det.settle_delay_ms = std::max<int64_t>(0, audio_ms_ - ts_ms);
            det.from_filtered   = from_flt;
            det.from_dpdfnet    = from_dpdf;
            det.is_nearmiss     = is_nm;
            hits.push_back(std::move(det));
        };

        if (b.triggered) {
            d.nm_pending = false; // Normal detection supersedes any climbing near-miss!
            d.nm_drop_frames = 0;
            if (cfg_.peak_settle_max_frames <= 0 || b.prob >= strong_thresh) {
                // Strong hit (or settling disabled): fire immediately with 0 ms extra latency!
                if (d.pending_hit && d.pending_prob > b.prob) {
                    emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf, false);
                } else {
                    emit_det(b.prob, b.ts_ms, b.from_flt, b.from_dpdf, false);
                }
            } else if (!d.pending_hit) {
                d.pending_hit           = true;
                d.pending_prob          = b.prob;
                d.pending_ts_ms         = b.ts_ms;
                d.pending_from_flt      = b.from_flt;
                d.pending_from_dpdf     = b.from_dpdf;
                d.pending_frames_waited = 0;
                d.pending_drop_frames   = 0;
            } else {
                const bool falling = (b.prob < d.pending_prob * 0.85f);
                if (b.prob > d.pending_prob) {
                    d.pending_prob      = b.prob;
                    d.pending_ts_ms     = b.ts_ms;
                    d.pending_from_flt  = b.from_flt;
                    d.pending_from_dpdf = b.from_dpdf;
                    d.pending_drop_frames = 0;
                } else if (falling) {
                    d.pending_drop_frames += std::max(1, b.embs_seen);
                }
                d.pending_frames_waited += std::max(1, b.embs_seen);
                // Allow 2 drop frames (160 ms) for lagged DPDFNet branch to finish peaking & draining final syllable
                if (d.pending_drop_frames >= 2 || d.pending_frames_waited >= cfg_.peak_settle_max_frames) {
                    emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf, false);
                }
            }
        } else if (d.pending_hit && b.embs_seen > 0) {
            // Lag-tolerant grace (up to 2 frames = 160 ms) so lagged DPDFNet peaks (50-80 ms behind raw)
            // can catch up and promote weak raw spikes to strong hits without chopping final syllables!
            d.pending_drop_frames   += std::max(1, b.embs_seen);
            d.pending_frames_waited += std::max(1, b.embs_seen);
            if (d.pending_drop_frames >= 2 || d.pending_frames_waited >= cfg_.peak_settle_max_frames) {
                emit_det(d.pending_prob, d.pending_ts_ms, d.pending_from_flt, d.pending_from_dpdf, false);
            }
        } else if (cfg_.nearmiss_threshold > 0.0f && (audio_ms_ - d.last_nm_ms) >= nm_cd_ms) {
            // Soft-ear near-miss peak settling with 2-frame drop grace so Moonshine always receives
            // the full unchopped wake phrase and never interrupts rising normal hits!
            if (b.nm_triggered) {
                if (!d.nm_pending) {
                    d.nm_pending       = true;
                    d.nm_prob          = b.nm_prob;
                    d.nm_ts_ms         = b.nm_ts_ms;
                    d.nm_from_flt      = b.nm_from_flt;
                    d.nm_from_dpdf     = b.nm_from_dpdf;
                    d.nm_frames_waited = 0;
                    d.nm_drop_frames   = 0;
                } else {
                    const bool falling = (b.nm_prob < d.nm_prob * 0.85f);
                    if (b.nm_prob > d.nm_prob) {
                        d.nm_prob      = b.nm_prob;
                        d.nm_ts_ms     = b.nm_ts_ms;
                        d.nm_from_flt  = b.nm_from_flt;
                        d.nm_from_dpdf = b.nm_from_dpdf;
                        d.nm_drop_frames = 0;
                    } else if (falling) {
                        d.nm_drop_frames += std::max(1, b.embs_seen);
                    }
                    d.nm_frames_waited += std::max(1, b.embs_seen);
                    if (d.nm_drop_frames >= 2 || d.nm_frames_waited >= 4) {
                        emit_det(d.nm_prob, d.nm_ts_ms, d.nm_from_flt, d.nm_from_dpdf, true);
                    }
                }
            } else if (d.nm_pending && b.embs_seen > 0) {
                d.nm_drop_frames   += std::max(1, b.embs_seen);
                d.nm_frames_waited += std::max(1, b.embs_seen);
                if (d.nm_drop_frames >= 2 || d.nm_frames_waited >= 4) {
                    emit_det(d.nm_prob, d.nm_ts_ms, d.nm_from_flt, d.nm_from_dpdf, true);
                }
            }
        }
    }

    audio_ms_      += static_cast<int64_t>((pcm16.size() * 1000) / 16000);
    total_samples_ += pcm16.size();
    return hits;
}

float WakeWordSession::peak_score(const std::string & model_name) const {
    for (const auto & d : detectors_) {
        if (d.name == model_name) return d.peak;
    }
    return 0.0f;
}

std::vector<int16_t> WakeWordSession::recent_audio_16k(size_t max_samples) const {
    const size_t cap   = pipe_raw_.audio.size();
    const size_t avail = std::min({max_samples, total_samples_, cap});
    std::vector<int16_t> out(avail);
    if (avail == 0) return out;
    const size_t start = (pipe_raw_.audio_pos + cap - avail) % cap;
    const size_t first = std::min(avail, cap - start);
    for (size_t i = 0; i < first; ++i) {
        const float v = std::clamp(pipe_raw_.audio[start + i], -32768.0f, 32767.0f);
        out[i] = static_cast<int16_t>(std::lround(v));
    }
    for (size_t i = first; i < avail; ++i) {
        const float v = std::clamp(pipe_raw_.audio[i - first], -32768.0f, 32767.0f);
        out[i] = static_cast<int16_t>(std::lround(v));
    }
    return out;
}

std::vector<float> WakeWordSession::recent_dpdfnet_audio_16k(size_t max_samples) const {
    if (!dpdf_state_ || total_dpdf_samples_ == 0 || dpdf_clean_ring_.empty()) return {};
    const size_t cap   = dpdf_clean_ring_.size();
    const size_t avail = std::min({max_samples, total_dpdf_samples_, cap});
    std::vector<float> out(avail);
    if (avail == 0) return out;
    const size_t start = (dpdf_clean_pos_ + cap - avail) % cap;
    const size_t first = std::min(avail, cap - start);
    std::memcpy(out.data(), dpdf_clean_ring_.data() + start, first * sizeof(float));
    if (avail > first) {
        std::memcpy(out.data() + first, dpdf_clean_ring_.data(), (avail - first) * sizeof(float));
    }
    return out;
}

} // namespace llama_voice
