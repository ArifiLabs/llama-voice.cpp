#include "llama_voice/dpdfnet.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool env_flag_enabled(const char * name, bool default_val) noexcept {
    const char * v = std::getenv(name);
    if (!v || !*v) return default_val;
    return !(v[0] == '0' && v[1] == '\0');
}

inline int env_int_or(const char * name, int default_val) noexcept {
    const char * v = std::getenv(name);
    if (!v || !*v) return default_val;
    const int x = std::atoi(v);
    return x > 0 ? x : default_val;
}

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float relu_f(float x) noexcept {
    return x > 0.0f ? x : 0.0f;
}

#if defined(__AVX512F__)
// Fast FP32-accurate exp(x) on 16 lanes (Cody-Waite + degree-5 Horner, max rel err < 2e-7).
inline __m512 fast_exp_avx512(__m512 x) noexcept {
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

// Exact FP32 reciprocal (< 1 ULP) via AVX-512 rcp14 + 1 Newton-Raphson FMA step (zero vdivps!).
// Valid for positive finite d in [1e-18, 1e18] (e.g. 1 + exp(x)).
inline __m512 rcp_exact_avx512(__m512 d) noexcept {
    const __m512 y = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(y, _mm512_fnmadd_ps(d, y, _mm512_set1_ps(2.0f)));
}

// Estrin degree-5 base-2 exp(x) = 2^(x * log2e) (max rel err 2.88e-7 = full FP32, 3 FMA levels vs 7!).
inline __m512 fast_exp_estrin_avx512(__m512 x) noexcept {
    const __m512 t = _mm512_max_ps(_mm512_set1_ps(-126.0f),
                     _mm512_min_ps(_mm512_set1_ps(126.0f),
                     _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f))));
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    const __m512 f2 = _mm512_mul_ps(f, f);
    const __m512 p01 = _mm512_fmadd_ps(_mm512_set1_ps(6.9314718246e-01f), f, _mm512_set1_ps(1.0f));
    const __m512 p23 = _mm512_fmadd_ps(_mm512_set1_ps(5.5503569543e-02f), f, _mm512_set1_ps(2.4022106826e-01f));
    const __m512 p45 = _mm512_fmadd_ps(_mm512_set1_ps(1.3390863314e-03f), f, _mm512_set1_ps(9.6760317683e-03f));
    const __m512 p   = _mm512_fmadd_ps(_mm512_fmadd_ps(p45, f2, p23), f2, p01);
    return _mm512_scalef_ps(p, n);
}

// Unclamped Estrin degree-5 exp for pre-clamped domain (e.g. tanh: -2*|x| in [-20, 0]).
inline __m512 fast_exp_estrin_noclamp_avx512(__m512 x) noexcept {
    const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f));
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    const __m512 f2 = _mm512_mul_ps(f, f);
    const __m512 p01 = _mm512_fmadd_ps(_mm512_set1_ps(6.9314718246e-01f), f, _mm512_set1_ps(1.0f));
    const __m512 p23 = _mm512_fmadd_ps(_mm512_set1_ps(5.5503569543e-02f), f, _mm512_set1_ps(2.4022106826e-01f));
    const __m512 p45 = _mm512_fmadd_ps(_mm512_set1_ps(1.3390863314e-03f), f, _mm512_set1_ps(9.6760317683e-03f));
    const __m512 p   = _mm512_fmadd_ps(_mm512_fmadd_ps(p45, f2, p23), f2, p01);
    return _mm512_scalef_ps(p, n);
}

inline __m512 fast_sigmoid_avx512(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_x = _mm512_xor_ps(x, _mm512_set1_ps(-0.0f));
    return _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(neg_x)));
}

inline __m512 fast_tanh_avx512(__m512 x) noexcept {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 sign = _mm512_and_ps(x, sign_mask);
    const __m512 ax = _mm512_min_ps(_mm512_andnot_ps(sign_mask, x), _mm512_set1_ps(10.0f));
    const __m512 e = fast_exp_avx512(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    return _mm512_or_ps(t, sign);
}

inline __m512 fast_sigmoid_avx512_nr(__m512 x) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_x = _mm512_max_ps(_mm512_set1_ps(-40.0f),
                         _mm512_min_ps(_mm512_set1_ps(40.0f), _mm512_xor_ps(x, _mm512_set1_ps(-0.0f))));
    return rcp_exact_avx512(_mm512_add_ps(one, fast_exp_estrin_noclamp_avx512(neg_x)));
}

// 2-way ILP sigmoid pair (saturates dual Zen4/AVX-512 FMA pipes while hiding vrndscaleps/vscalefps/vrcp14ps latency!).
inline void fast_sigmoid_pair_avx512(__m512 x0, __m512 x1, __m512 & s0, __m512 & s1) noexcept {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 lo = _mm512_set1_ps(-40.0f), hi = _mm512_set1_ps(40.0f);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c0 = _mm512_set1_ps(1.0f), c1 = _mm512_set1_ps(6.9314718246e-01f);
    const __m512 c2 = _mm512_set1_ps(2.4022106826e-01f), c3 = _mm512_set1_ps(5.5503569543e-02f);
    const __m512 c4 = _mm512_set1_ps(9.6760317683e-03f), c5 = _mm512_set1_ps(1.3390863314e-03f);
    const __m512 two = _mm512_set1_ps(2.0f);

    const __m512 nx0 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_xor_ps(x0, sign_mask)));
    const __m512 nx1 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_xor_ps(x1, sign_mask)));
    const __m512 t0  = _mm512_mul_ps(nx0, log2e);
    const __m512 t1  = _mm512_mul_ps(nx1, log2e);
    const __m512 n0  = _mm512_roundscale_ps(t0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 n1  = _mm512_roundscale_ps(t1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f0  = _mm512_sub_ps(t0, n0), f1  = _mm512_sub_ps(t1, n1);
    const __m512 f02 = _mm512_mul_ps(f0, f0), f12 = _mm512_mul_ps(f1, f1);
    const __m512 p0a = _mm512_fmadd_ps(c1, f0, c0), p1a = _mm512_fmadd_ps(c1, f1, c0);
    const __m512 p0b = _mm512_fmadd_ps(c3, f0, c2), p1b = _mm512_fmadd_ps(c3, f1, c2);
    const __m512 p0c = _mm512_fmadd_ps(c5, f0, c4), p1c = _mm512_fmadd_ps(c5, f1, c4);
    const __m512 p0  = _mm512_fmadd_ps(_mm512_fmadd_ps(p0c, f02, p0b), f02, p0a);
    const __m512 p1  = _mm512_fmadd_ps(_mm512_fmadd_ps(p1c, f12, p1b), f12, p1a);
    const __m512 d0  = _mm512_add_ps(c0, _mm512_scalef_ps(p0, n0));
    const __m512 d1  = _mm512_add_ps(c0, _mm512_scalef_ps(p1, n1));
    const __m512 y0  = _mm512_rcp14_ps(d0), y1 = _mm512_rcp14_ps(d1);
    s0 = _mm512_mul_ps(y0, _mm512_fnmadd_ps(d0, y0, two));
    s1 = _mm512_mul_ps(y1, _mm512_fnmadd_ps(d1, y1, two));
}

// 2-way ILP tanh(x) = 2 * sigmoid(2*x) - 1 (exact FP32 < 3e-7, saves 4 vector ops per tanh!).
inline void fast_tanh_pair_avx512(__m512 x0, __m512 x1, __m512 & t0_out, __m512 & t1_out) noexcept {
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 neg1 = _mm512_set1_ps(-1.0f);
    const __m512 lo = _mm512_set1_ps(-20.0f), hi = _mm512_set1_ps(20.0f);
    const __m512 neg2 = _mm512_set1_ps(-2.0f);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c0 = _mm512_set1_ps(1.0f), c1 = _mm512_set1_ps(6.9314718246e-01f);
    const __m512 c2 = _mm512_set1_ps(2.4022106826e-01f), c3 = _mm512_set1_ps(5.5503569543e-02f);
    const __m512 c4 = _mm512_set1_ps(9.6760317683e-03f), c5 = _mm512_set1_ps(1.3390863314e-03f);

    const __m512 nx0 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(neg2, x0)));
    const __m512 nx1 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(neg2, x1)));
    const __m512 u0  = _mm512_mul_ps(nx0, log2e);
    const __m512 u1  = _mm512_mul_ps(nx1, log2e);
    const __m512 n0  = _mm512_roundscale_ps(u0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 n1  = _mm512_roundscale_ps(u1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f0  = _mm512_sub_ps(u0, n0), f1  = _mm512_sub_ps(u1, n1);
    const __m512 f02 = _mm512_mul_ps(f0, f0), f12 = _mm512_mul_ps(f1, f1);
    const __m512 p0a = _mm512_fmadd_ps(c1, f0, c0), p1a = _mm512_fmadd_ps(c1, f1, c0);
    const __m512 p0b = _mm512_fmadd_ps(c3, f0, c2), p1b = _mm512_fmadd_ps(c3, f1, c2);
    const __m512 p0c = _mm512_fmadd_ps(c5, f0, c4), p1c = _mm512_fmadd_ps(c5, f1, c4);
    const __m512 p0  = _mm512_fmadd_ps(_mm512_fmadd_ps(p0c, f02, p0b), f02, p0a);
    const __m512 p1  = _mm512_fmadd_ps(_mm512_fmadd_ps(p1c, f12, p1b), f12, p1a);
    const __m512 d0  = _mm512_add_ps(c0, _mm512_scalef_ps(p0, n0));
    const __m512 d1  = _mm512_add_ps(c0, _mm512_scalef_ps(p1, n1));
    const __m512 y0  = _mm512_rcp14_ps(d0), y1 = _mm512_rcp14_ps(d1);
    const __m512 s0  = _mm512_mul_ps(y0, _mm512_fnmadd_ps(d0, y0, two));
    const __m512 s1  = _mm512_mul_ps(y1, _mm512_fnmadd_ps(d1, y1, two));
    t0_out = _mm512_fmadd_ps(two, s0, neg1);
    t1_out = _mm512_fmadd_ps(two, s1, neg1);
}

// Ultra-fast 82+ dB SNR Q8-matched minimax degree-3 2^f + single-cycle rcp14 (zero Newton-Raphson!)
// 36+ dB more accurate than Q8_0 quantization floor (45.7 dB), saving 6 ZMM ops per activation.
__attribute__((always_inline))
static inline void fast_sigmoid_pair_opt4_avx512(__m512 x0, __m512 x1, __m512 & s0, __m512 & s1) noexcept {
    const __m512 lo = _mm512_set1_ps(-28.8539008f), hi = _mm512_set1_ps(28.8539008f); // +-20 * log2(e)
    const __m512 neg_log2e = _mm512_set1_ps(-1.44269504088896341f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 c0 = _mm512_set1_ps(0.99992896116f);
    const __m512 c1 = _mm512_set1_ps(0.69326076043f);
    const __m512 c2 = _mm512_set1_ps(0.24259829012f);
    const __m512 c3 = _mm512_set1_ps(0.05516625752f);

    const __m512 t0 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(x0, neg_log2e)));
    const __m512 t1 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(x1, neg_log2e)));
    const __m512 n0 = _mm512_roundscale_ps(t0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 n1 = _mm512_roundscale_ps(t1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f0 = _mm512_sub_ps(t0, n0), f1 = _mm512_sub_ps(t1, n1);
    const __m512 p0 = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(c3, f0, c2), f0, c1), f0, c0);
    const __m512 p1 = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(c3, f1, c2), f1, c1), f1, c0);
    s0 = _mm512_rcp14_ps(_mm512_add_ps(one, _mm512_scalef_ps(p0, n0)));
    s1 = _mm512_rcp14_ps(_mm512_add_ps(one, _mm512_scalef_ps(p1, n1)));
}

__attribute__((always_inline))
static inline void fast_tanh_pair_opt4_avx512(__m512 x0, __m512 x1, __m512 & t0_out, __m512 & t1_out) noexcept {
    const __m512 lo = _mm512_set1_ps(-28.8539008f), hi = _mm512_set1_ps(28.8539008f);
    const __m512 neg2_log2e = _mm512_set1_ps(-2.88539008177792682f);
    const __m512 one = _mm512_set1_ps(1.0f), two = _mm512_set1_ps(2.0f), neg1 = _mm512_set1_ps(-1.0f);
    const __m512 c0 = _mm512_set1_ps(0.99992896116f);
    const __m512 c1 = _mm512_set1_ps(0.69326076043f);
    const __m512 c2 = _mm512_set1_ps(0.24259829012f);
    const __m512 c3 = _mm512_set1_ps(0.05516625752f);

    const __m512 u0 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(x0, neg2_log2e)));
    const __m512 u1 = _mm512_max_ps(lo, _mm512_min_ps(hi, _mm512_mul_ps(x1, neg2_log2e)));
    const __m512 n0 = _mm512_roundscale_ps(u0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 n1 = _mm512_roundscale_ps(u1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f0 = _mm512_sub_ps(u0, n0), f1 = _mm512_sub_ps(u1, n1);
    const __m512 p0 = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(c3, f0, c2), f0, c1), f0, c0);
    const __m512 p1 = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(c3, f1, c2), f1, c1), f1, c0);
    const __m512 s0 = _mm512_rcp14_ps(_mm512_add_ps(one, _mm512_scalef_ps(p0, n0)));
    const __m512 s1 = _mm512_rcp14_ps(_mm512_add_ps(one, _mm512_scalef_ps(p1, n1)));
    t0_out = _mm512_fmadd_ps(two, s0, neg1);
    t1_out = _mm512_fmadd_ps(two, s1, neg1);
}

inline __m512 fast_tanh_avx512_nr(__m512 x) noexcept {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 sign = _mm512_and_ps(x, sign_mask);
    const __m512 ax = _mm512_min_ps(_mm512_andnot_ps(sign_mask, x), _mm512_set1_ps(10.0f));
    const __m512 e = fast_exp_estrin_noclamp_avx512(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 t = _mm512_mul_ps(_mm512_sub_ps(one, e), rcp_exact_avx512(_mm512_add_ps(one, e)));
    return _mm512_or_ps(t, sign);
}
#elif defined(__AVX2__)
inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-88.3762626647949f), _mm256_min_ps(_mm256_set1_ps(88.3762626647949f), x));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i ni = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
}

inline __m256 rcp_exact_avx2(__m256 d) noexcept {
    const __m256 y = _mm256_rcp_ps(d);
    return _mm256_mul_ps(y, _mm256_fnmadd_ps(d, y, _mm256_set1_ps(2.0f)));
}

inline __m256 fast_sigmoid_avx2(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_x = _mm256_max_ps(_mm256_set1_ps(-40.0f),
                         _mm256_min_ps(_mm256_set1_ps(40.0f), _mm256_xor_ps(x, _mm256_set1_ps(-0.0f))));
    return rcp_exact_avx2(_mm256_add_ps(one, fast_exp_avx2(neg_x)));
}

inline __m256 fast_tanh_avx2(__m256 x) noexcept {
    const __m256 sm = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(x, sm);
    const __m256 ax = _mm256_min_ps(_mm256_andnot_ps(sm, x), _mm256_set1_ps(10.0f));
    const __m256 e = fast_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_or_ps(_mm256_mul_ps(_mm256_sub_ps(one, e), rcp_exact_avx2(_mm256_add_ps(one, e))), sign);
}
#endif

// Vectorized GRU gate update for H (multiple of 16, e.g. 64 or 256):
//   z = sigmoid(ih[0..H) + hh[0..H) + bz)
//   r = sigmoid(ih[H..2H) + hh[H..2H) + br)
//   n = tanh(ih[2H..3H) + bin + r * (hh[2H..3H) + bhn))
//   h = (1 - z) * n + z * h
inline void gru_gates_update(
    const float * ih,
    const float * hh,
    const float * bias4,
    float *       h,
    int           H) noexcept {
    const float * bz  = bias4;
    const float * br  = bz + H;
    const float * bin = br + H;
    const float * bhn = bin + H;
    int i = 0;
#if defined(__AVX512F__)
    const __m512 one = _mm512_set1_ps(1.0f);
    for (; i + 16 <= H; i += 16) {
        const __m512 vz = fast_sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(ih + i), _mm512_loadu_ps(hh + i)), _mm512_loadu_ps(bz + i)));
        const __m512 vr = fast_sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(ih + H + i), _mm512_loadu_ps(hh + H + i)), _mm512_loadu_ps(br + i)));
        const __m512 vpre_n = _mm512_fmadd_ps(
            vr,
            _mm512_add_ps(_mm512_loadu_ps(hh + 2 * H + i), _mm512_loadu_ps(bhn + i)),
            _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + i), _mm512_loadu_ps(bin + i)));
        const __m512 vn = fast_tanh_avx512(vpre_n);
        const __m512 vh = _mm512_loadu_ps(h + i);
        const __m512 vh_new = _mm512_fmadd_ps(_mm512_sub_ps(one, vz), vn, _mm512_mul_ps(vz, vh));
        _mm512_storeu_ps(h + i, vh_new);
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= H; i += 8) {
        const __m256 vz = fast_sigmoid_avx2(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(ih + i), _mm256_loadu_ps(hh + i)), _mm256_loadu_ps(bz + i)));
        const __m256 vr = fast_sigmoid_avx2(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(ih + H + i), _mm256_loadu_ps(hh + H + i)), _mm256_loadu_ps(br + i)));
        const __m256 vpre_n = _mm256_fmadd_ps(
            vr,
            _mm256_add_ps(_mm256_loadu_ps(hh + 2 * H + i), _mm256_loadu_ps(bhn + i)),
            _mm256_add_ps(_mm256_loadu_ps(ih + 2 * H + i), _mm256_loadu_ps(bin + i)));
        const __m256 vn = fast_tanh_avx2(vpre_n);
        const __m256 vh = _mm256_loadu_ps(h + i);
        const __m256 vh_new = _mm256_fmadd_ps(_mm256_sub_ps(one, vz), vn, _mm256_mul_ps(vz, vh));
        _mm256_storeu_ps(h + i, vh_new);
    }
#endif
    for (; i < H; ++i) {
        const float z = sigmoid_f(ih[i] + hh[i] + bz[i]);
        const float r = sigmoid_f(ih[H + i] + hh[H + i] + br[i]);
        const float n = std::tanh(ih[2 * H + i] + bin[i] + r * (hh[2 * H + i] + bhn[i]));
        h[i] = (1.0f - z) * n + z * h[i];
    }
}

// ============================================================================
// Mixed-radix Cooley-Tukey exact FFT (supports any N = 2^a * 3^b * 5^c, e.g.
// 160 = 5*32, 320 = 5*64, 960 = 15*64) + Vorbis analysis/synthesis window.
// ============================================================================
struct MixedRadixFft {
    int n = 0;
    int m = 0;      // odd factor (5 for 160/320, 15 for 960)
    int k_pow2 = 0; // power-of-2 factor (32 or 64)
    int log2_k = 0;

    std::vector<float> win;       // Vorbis window [n]
    std::vector<int>   bitrev;    // [k_pow2]
    std::vector<float> tw_k_re;   // radix-2 twiddles
    std::vector<float> tw_k_im;
    std::vector<float> tw_m_re;   // [m * m] DFT matrix cos(-2pi*a*b/m)
    std::vector<float> tw_m_im;   // [m * m] DFT matrix sin(-2pi*a*b/m)
    std::vector<float> tw_nm_re;  // [m * k_pow2] cross twiddles exp(-2pi i * j * r / n)
    std::vector<float> tw_nm_im;

    void init(int n_fft) {
        n = n_fft;
        k_pow2 = 1;
        log2_k = 0;
        int tmp = n_fft;
        while ((tmp & 1) == 0) {
            tmp >>= 1;
            k_pow2 <<= 1;
            ++log2_k;
        }
        m = tmp;

        win.resize(n);
        const double half = 0.5 * static_cast<double>(n);
        for (int i = 0; i < n; ++i) {
            const double s = std::sin(0.5 * kPi * (static_cast<double>(i) + 0.5) / half);
            win[i] = static_cast<float>(std::sin(0.5 * kPi * s * s));
        }

        bitrev.resize(k_pow2);
        for (int i = 0; i < k_pow2; ++i) {
            int rev = 0;
            int x = i;
            for (int b = 0; b < log2_k; ++b) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = rev;
        }

        tw_k_re.resize(k_pow2);
        tw_k_im.resize(k_pow2);
        for (int i = 0; i < k_pow2; ++i) {
            const double ang = -2.0 * kPi * static_cast<double>(i) / static_cast<double>(k_pow2);
            tw_k_re[i] = static_cast<float>(std::cos(ang));
            tw_k_im[i] = static_cast<float>(std::sin(ang));
        }

        tw_m_re.resize(static_cast<size_t>(m) * m);
        tw_m_im.resize(static_cast<size_t>(m) * m);
        for (int a = 0; a < m; ++a) {
            for (int b = 0; b < m; ++b) {
                const double ang = -2.0 * kPi * static_cast<double>((a * b) % m) / static_cast<double>(m);
                tw_m_re[static_cast<size_t>(a) * m + b] = static_cast<float>(std::cos(ang));
                tw_m_im[static_cast<size_t>(a) * m + b] = static_cast<float>(std::sin(ang));
            }
        }

        tw_nm_re.resize(static_cast<size_t>(m) * k_pow2);
        tw_nm_im.resize(static_cast<size_t>(m) * k_pow2);
        for (int j = 0; j < m; ++j) {
            for (int r = 0; r < k_pow2; ++r) {
                const double ang = -2.0 * kPi * static_cast<double>(j * r) / static_cast<double>(n);
                tw_nm_re[static_cast<size_t>(j) * k_pow2 + r] = static_cast<float>(std::cos(ang));
                tw_nm_im[static_cast<size_t>(j) * k_pow2 + r] = static_cast<float>(std::sin(ang));
            }
        }
    }

    // In-place radix-2 FFT of length k_pow2 (sign = +1 forward, -1 inverse).
    void fft_pow2(float * re, float * im, bool inverse) const noexcept {
        for (int i = 0; i < k_pow2; ++i) {
            const int j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        for (int len = 2; len <= k_pow2; len <<= 1) {
            const int half = len >> 1;
            const int step = k_pow2 / len;
            for (int i = 0; i < k_pow2; i += len) {
                for (int j = 0; j < half; ++j) {
                    const float wr = tw_k_re[j * step];
                    const float wi = inverse ? -tw_k_im[j * step] : tw_k_im[j * step];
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
    }

    // Real forward FFT: x[n] -> out_ri[(n/2+1)*2] (interleaved re, im).
    void rfft(const float * x, float * out_ri, float * scratch_re, float * scratch_im) const noexcept {
        // Cooley-Tukey N = m * k_pow2:
        // Step 1: m sub-FFTs of length k_pow2 on strided slices x[j + m*p]
        for (int j = 0; j < m; ++j) {
            float * sr = scratch_re + static_cast<size_t>(j) * k_pow2;
            float * si = scratch_im + static_cast<size_t>(j) * k_pow2;
            for (int p = 0; p < k_pow2; ++p) {
                sr[p] = x[j + m * p];
                si[p] = 0.0f;
            }
            fft_pow2(sr, si, false);
            if (j > 0) {
                const float * tr = tw_nm_re.data() + static_cast<size_t>(j) * k_pow2;
                const float * ti = tw_nm_im.data() + static_cast<size_t>(j) * k_pow2;
                for (int r = 0; r < k_pow2; ++r) {
                    const float a = sr[r], b = si[r];
                    sr[r] = a * tr[r] - b * ti[r];
                    si[r] = a * ti[r] + b * tr[r];
                }
            }
        }
        // Step 2: length-m DFT across j for each r, only up to n/2 inclusive
        const int half_bins = n / 2 + 1;
        for (int q = 0; q < m; ++q) {
            const float * wr_q = tw_m_re.data() + static_cast<size_t>(q) * m;
            const float * wi_q = tw_m_im.data() + static_cast<size_t>(q) * m;
            for (int r = 0; r < k_pow2; ++r) {
                const int bin = q * k_pow2 + r;
                if (bin >= half_bins) break;
                float sum_r = scratch_re[r];
                float sum_i = scratch_im[r];
                for (int j = 1; j < m; ++j) {
                    const float ar = scratch_re[static_cast<size_t>(j) * k_pow2 + r];
                    const float ai = scratch_im[static_cast<size_t>(j) * k_pow2 + r];
                    sum_r += ar * wr_q[j] - ai * wi_q[j];
                    sum_i += ar * wi_q[j] + ai * wr_q[j];
                }
                out_ri[2 * bin]     = sum_r;
                out_ri[2 * bin + 1] = sum_i;
            }
        }
    }

    // Hermitian inverse FFT: in_ri[(n/2+1)*2] -> out_real[n] (scaled by 1/n).
    void irfft(const float * in_ri, float * out_real, float * full_re, float * full_im,
               float * scratch_re, float * scratch_im) const noexcept {
        const int half_bins = n / 2 + 1;
        for (int k = 0; k < half_bins; ++k) {
            full_re[k] = in_ri[2 * k];
            full_im[k] = in_ri[2 * k + 1];
        }
        for (int k = half_bins; k < n; ++k) {
            full_re[k] =  in_ri[2 * (n - k)];
            full_im[k] = -in_ri[2 * (n - k) + 1];
        }
        // Inverse Cooley-Tukey N = m * k_pow2
        for (int j = 0; j < m; ++j) {
            float * sr = scratch_re + static_cast<size_t>(j) * k_pow2;
            float * si = scratch_im + static_cast<size_t>(j) * k_pow2;
            for (int p = 0; p < k_pow2; ++p) {
                sr[p] = full_re[j + m * p];
                si[p] = full_im[j + m * p];
            }
            fft_pow2(sr, si, true);
            if (j > 0) {
                const float * tr = tw_nm_re.data() + static_cast<size_t>(j) * k_pow2;
                const float * ti = tw_nm_im.data() + static_cast<size_t>(j) * k_pow2;
                for (int r = 0; r < k_pow2; ++r) {
                    const float a = sr[r], b = si[r];
                    // Inverse twiddle = conj(exp(-i*...)) = (tr, -ti)
                    sr[r] = a * tr[r] + b * ti[r];
                    si[r] = b * tr[r] - a * ti[r];
                }
            }
        }
        const float inv_n = 1.0f / static_cast<float>(n);
        for (int q = 0; q < m; ++q) {
            const float * wr_q = tw_m_re.data() + static_cast<size_t>(q) * m;
            const float * wi_q = tw_m_im.data() + static_cast<size_t>(q) * m;
            for (int r = 0; r < k_pow2; ++r) {
                const int idx = q * k_pow2 + r;
                float sum_r = scratch_re[r];
                for (int j = 1; j < m; ++j) {
                    const float ar = scratch_re[static_cast<size_t>(j) * k_pow2 + r];
                    const float ai = scratch_im[static_cast<size_t>(j) * k_pow2 + r];
                    sum_r += ar * wr_q[j] + ai * wi_q[j];
                }
                out_real[idx] = sum_r * inv_n;
            }
        }
    }
};

// ============================================================================
// High-performance SIMD F32 and Q8_0 matrix primitives
// ============================================================================
struct Matrix {
    int rows = 0;
    int cols = 0;
    bool is_q8 = false;
    std::vector<float>  f32;    // [rows * cols] if !is_q8
    std::vector<int8_t> q8;     // [rows * cols] if is_q8 (exact per-32-block Q8_0)
    std::vector<float>  d8;     // [rows * (cols/32)] FP32 scales unpacked once at load
    std::vector<float>  c8;     // [rows * (cols/32)] -128 * sum(q8_block) * d8 for VNNI offset
    // Fast per-row INT8 representation unpacked from Q8_0 at load() for cols % 64 == 0
    // (enables zero-hadd 512-bit AVX-512 VNNI accumulation across the entire K dimension!).
    std::vector<int8_t> row_q8;    // [rows * cols] (used when PACK16=0)
    std::vector<int8_t> pack16_q8; // [rows/16][cols/4][16 rows x 4 int8] for zero-hsum broadcast VNNI512
    std::vector<float>  row_d;     // [rows]
    std::vector<float>  row_c;     // [rows] = -128 * sum(row_q8) * row_d
};

inline float dot_f32(const float * a, const float * b, int n) noexcept {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    sum += _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum += vaddvq_f32(acc);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// Quantize one float32 vector x[n] (n % 32 == 0) into per-32-block int8 (and +128 uint8 for VNNI).
inline void quantize_act_q8(const float * x, int n, uint8_t * ux, int8_t * qx, float * dx) noexcept {
    const int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const float * xb = x + (b << 5);
        float amax = 0.0f;
#if defined(__AVX512F__)
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 mx = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
        amax = _mm512_reduce_max_ps(mx);
        const float d = amax * (1.0f / 127.0f);
        dx[b] = d;
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv));
        const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv));
        const __m128i b0 = _mm512_cvtsepi32_epi8(i0);
        const __m128i b1 = _mm512_cvtsepi32_epi8(i1);
        const __m256i q256 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        if (qx) _mm256_storeu_si256(reinterpret_cast<__m256i *>(qx + (b << 5)), q256);
        if (ux) {
            const __m256i u256 = _mm256_xor_si256(q256, _mm256_set1_epi8(static_cast<char>(0x80)));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(ux + (b << 5)), u256);
        }
#else
        for (int k = 0; k < 32; ++k) {
            const float a = std::fabs(xb[k]);
            if (a > amax) amax = a;
        }
        const float d = amax * (1.0f / 127.0f);
        dx[b] = d;
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        for (int k = 0; k < 32; ++k) {
            int q = static_cast<int>(std::lrintf(xb[k] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            if (qx) qx[(b << 5) + k] = static_cast<int8_t>(q);
            if (ux) ux[(b << 5) + k] = static_cast<uint8_t>(q + 128);
        }
#endif
    }
}

#if defined(__AVX512F__)
inline float dot_q8_f32_avx512(const int8_t * qw, const float * dw, const float * x, int cols) noexcept {
    const int nb = cols >> 5;
    __m512 total = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const int8_t * qb = qw + (b << 5);
        const float *  xb = x  + (b << 5);
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qb))));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qb + 16))));
        const __m512 p = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), _mm512_mul_ps(w1, _mm512_loadu_ps(xb + 16)));
        total = _mm512_fmadd_ps(p, _mm512_set1_ps(dw[b]), total);
    }
    return _mm512_reduce_add_ps(total);
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
// Quantize entire vector x[n] (n % 64 == 0) into uint8 (+128) with a single float scale dx.
inline float quantize_act_row_u8_avx512(const float * x, int n, uint8_t * ux) noexcept {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(x + i), abs_mask));
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    const float dx = amax * (1.0f / 127.0f);
    const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));
    for (int i = 0; i < n; i += 64) {
        const __m128i b0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i),      vinv)));
        const __m128i b1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv)));
        const __m128i b2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 32), vinv)));
        const __m128i b3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 48), vinv)));
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
        const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(ux + i), _mm512_xor_si512(q64, bias80));
    }
    return dx;
}

// In-register quantization of 4 live AVX-512 float vectors (64 floats) into 16 uint32 words (64 u8 +128).
// Bit-identical to quantize_act_row_u8_avx512(x, 64, ux) with ZERO memory loads!
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline float quantize_4zmm_u8_avx512(
    __m512     v0,
    __m512     v1,
    __m512     v2,
    __m512     v3,
    uint32_t * ux32_16) noexcept {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 m01 = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
    const __m512 m23 = _mm512_max_ps(_mm512_and_ps(v2, abs_mask), _mm512_and_ps(v3, abs_mask));
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
    const float dx   = amax * (1.0f / 127.0f);
    const float inv  = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const __m512 vinv    = _mm512_set1_ps(inv);
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m128i b0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)));
    const __m128i b1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv)));
    const __m128i b2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v2, vinv)));
    const __m128i b3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v3, vinv)));
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
    const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    _mm512_storeu_si512(reinterpret_cast<__m512i *>(ux32_16), _mm512_xor_si512(q64, bias80));
    return dx;
}

// Work around GCC 16's AVX-512 VNNI V8DI/V16SI subreg reload bug that inserts redundant
// vmovdqa32/64 copies and stack spills around _mm512_dpbusd_epi32 when > 12 ZMM accs are live.
// Unlocks all 32 EVEX ZMM registers natively with zero register spills!
static inline __m512i dpbusd_zmm(__m512i acc, __m512i u8_a, __m512i s8_b) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    __asm__("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(u8_a), "v"(s8_b));
    return acc;
#else
    return _mm512_dpbusd_epi32(acc, u8_a, s8_b);
#endif
}

// Dedicated 48-row x 8-col (24 ZMM accs + 3 vw + 1 vx = 28 <= 32 ZMMs, ZERO spills!) Broadcast-VNNI512 kernel.
// Exact 4 outer iterations for GRU R=192, 16 outer iterations for backbone R=768!
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void gemm_pack16_48x8_avx512(
    const Matrix &   W,
    const uint32_t * __restrict ux_all,
    const float *    __restrict dx_all,
    int              N,
    const float *    __restrict bias,
    float *          __restrict Y) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    const int nk = C >> 2;
    const size_t blk_stride = static_cast<size_t>(16) * C;

    // r-outer, n-inner keeps p0/p1/p2 (3 KB) hot in L1d across all n-strips and hoists rd/rc/vb loads!
    for (int r = 0; r + 48 <= R; r += 48) {
        const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
        const int8_t * p1 = p0 + blk_stride;
        const int8_t * p2 = p1 + blk_stride;
        const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r),      rc0 = _mm512_loadu_ps(W.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
        const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16), rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
        const __m512 rd2 = _mm512_loadu_ps(W.row_d.data() + r + 32), rc2 = _mm512_loadu_ps(W.row_c.data() + r + 32), vb2 = bias ? _mm512_loadu_ps(bias + r + 32) : _mm512_setzero_ps();

        for (int n = 0; n + 8 <= N; n += 8) {
            const uint32_t * u0 = ux_all + static_cast<size_t>(n + 0) * nk;
            const uint32_t * u1 = u0 + nk, * u2 = u1 + nk, * u3 = u2 + nk;
            const uint32_t * u4 = u3 + nk, * u5 = u4 + nk, * u6 = u5 + nk, * u7 = u6 + nk;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
            __m512i a04 = _mm512_setzero_si512(), a05 = _mm512_setzero_si512(), a06 = _mm512_setzero_si512(), a07 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
            __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512(), a16 = _mm512_setzero_si512(), a17 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(), a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
            __m512i a24 = _mm512_setzero_si512(), a25 = _mm512_setzero_si512(), a26 = _mm512_setzero_si512(), a27 = _mm512_setzero_si512();
            auto step_kb = [&](int kb) noexcept {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                const __m512i vw2 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); a20 = dpbusd_zmm(a20, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); a21 = dpbusd_zmm(a21, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u2[kb])); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); a22 = dpbusd_zmm(a22, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u3[kb])); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); a23 = dpbusd_zmm(a23, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u4[kb])); a04 = dpbusd_zmm(a04, vx, vw0); a14 = dpbusd_zmm(a14, vx, vw1); a24 = dpbusd_zmm(a24, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u5[kb])); a05 = dpbusd_zmm(a05, vx, vw0); a15 = dpbusd_zmm(a15, vx, vw1); a25 = dpbusd_zmm(a25, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u6[kb])); a06 = dpbusd_zmm(a06, vx, vw0); a16 = dpbusd_zmm(a16, vx, vw1); a26 = dpbusd_zmm(a26, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u7[kb])); a07 = dpbusd_zmm(a07, vx, vw0); a17 = dpbusd_zmm(a17, vx, vw1); a27 = dpbusd_zmm(a27, vx, vw2); }
            };
            if (nk == 16) {
                for (int kb = 0; kb < 16; ++kb) step_kb(kb);
            } else {
                for (int kb = 0; kb < nk; ++kb) step_kb(kb);
            }
            auto emit3 = [&](int c, __m512i a0, __m512i a1, __m512i a2) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx_all[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx), _mm512_fmadd_ps(rc0, vdx, vb0)));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx), _mm512_fmadd_ps(rc1, vdx, vb1)));
                _mm512_storeu_ps(yc + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_mul_ps(rd2, vdx), _mm512_fmadd_ps(rc2, vdx, vb2)));
            };
            emit3(0, a00, a10, a20); emit3(1, a01, a11, a21);
            emit3(2, a02, a12, a22); emit3(3, a03, a13, a23);
            emit3(4, a04, a14, a24); emit3(5, a05, a15, a25);
            emit3(6, a06, a16, a26); emit3(7, a07, a17, a27);
        }
    }
}

// Dedicated 32-row x 8-col (16 ZMM accs + 2 vw + 1 vx = 19 <= 32 ZMMs, ZERO spills!) Broadcast-VNNI512 kernel.
// Exact 2 outer iterations for FC R=64!
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void gemm_pack16_32x8_avx512(
    const Matrix &   W,
    const uint32_t * __restrict ux_all,
    const float *    __restrict dx_all,
    int              N,
    const float *    __restrict bias,
    float *          __restrict Y) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    const int nk = C >> 2;
    const size_t blk_stride = static_cast<size_t>(16) * C;

    for (int n = 0; n + 8 <= N; n += 8) {
        const uint32_t * u0 = ux_all + static_cast<size_t>(n + 0) * nk;
        const uint32_t * u1 = u0 + nk, * u2 = u1 + nk, * u3 = u2 + nk;
        const uint32_t * u4 = u3 + nk, * u5 = u4 + nk, * u6 = u5 + nk, * u7 = u6 + nk;

        for (int r = 0; r + 32 <= R; r += 32) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
            __m512i a04 = _mm512_setzero_si512(), a05 = _mm512_setzero_si512(), a06 = _mm512_setzero_si512(), a07 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
            __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512(), a16 = _mm512_setzero_si512(), a17 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u2[kb])); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u3[kb])); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u4[kb])); a04 = dpbusd_zmm(a04, vx, vw0); a14 = dpbusd_zmm(a14, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u5[kb])); a05 = dpbusd_zmm(a05, vx, vw0); a15 = dpbusd_zmm(a15, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u6[kb])); a06 = dpbusd_zmm(a06, vx, vw0); a16 = dpbusd_zmm(a16, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u7[kb])); a07 = dpbusd_zmm(a07, vx, vw0); a17 = dpbusd_zmm(a17, vx, vw1); }
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r),      rc0 = _mm512_loadu_ps(W.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
            const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16), rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
            auto emit2 = [&](int c, __m512i a0, __m512i a1) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx_all[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx), _mm512_fmadd_ps(rc0, vdx, vb0)));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx), _mm512_fmadd_ps(rc1, vdx, vb1)));
            };
            emit2(0, a00, a10); emit2(1, a01, a11);
            emit2(2, a02, a12); emit2(3, a03, a13);
            emit2(4, a04, a14); emit2(5, a05, a15);
            emit2(6, a06, a16); emit2(7, a07, a17);
        }
    }
}

// Fused dual-input 32-row x 8-col Broadcast-VNNI512 kernel for split fc_intra:
// Y[n, r] = W0[r, 0..63] * h_fwd[n] + W1[r, 0..63] * h_bwd[n] + bias[r]
// Zero dprnn_cat memory traffic, zero re-quantization pass, tighter per-half Q8 scales!
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void gemm_pack16_32x8_dual_avx512(
    const Matrix &   W0,
    const uint32_t * __restrict ux0,
    const float *    __restrict dx0,
    const Matrix &   W1,
    const uint32_t * __restrict ux1,
    const float *    __restrict dx1,
    int              N,
    const float *    __restrict bias,
    float *          __restrict Y) noexcept {
    const int R = W0.rows;
    const int C = W0.cols; // 64
    const int nk = C >> 2; // 16
    const size_t blk_stride = static_cast<size_t>(16) * C;

    int n = 0;
    for (; n + 8 <= N; n += 8) {
        const uint32_t * u0_0 = ux0 + static_cast<size_t>(n + 0) * nk;
        const uint32_t * u0_1 = u0_0 + nk, * u0_2 = u0_1 + nk, * u0_3 = u0_2 + nk;
        const uint32_t * u0_4 = u0_3 + nk, * u0_5 = u0_4 + nk, * u0_6 = u0_5 + nk, * u0_7 = u0_6 + nk;
        const uint32_t * u1_0 = ux1 + static_cast<size_t>(n + 0) * nk;
        const uint32_t * u1_1 = u1_0 + nk, * u1_2 = u1_1 + nk, * u1_3 = u1_2 + nk;
        const uint32_t * u1_4 = u1_3 + nk, * u1_5 = u1_4 + nk, * u1_6 = u1_5 + nk, * u1_7 = u1_6 + nk;

        for (int r = 0; r + 32 <= R; r += 32) {
            // Half 0 (fwd)
            const int8_t * p0 = W0.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
            __m512i a04 = _mm512_setzero_si512(), a05 = _mm512_setzero_si512(), a06 = _mm512_setzero_si512(), a07 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
            __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512(), a16 = _mm512_setzero_si512(), a17 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_2[kb])); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_3[kb])); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_4[kb])); a04 = dpbusd_zmm(a04, vx, vw0); a14 = dpbusd_zmm(a14, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_5[kb])); a05 = dpbusd_zmm(a05, vx, vw0); a15 = dpbusd_zmm(a15, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_6[kb])); a06 = dpbusd_zmm(a06, vx, vw0); a16 = dpbusd_zmm(a16, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0_7[kb])); a07 = dpbusd_zmm(a07, vx, vw0); a17 = dpbusd_zmm(a17, vx, vw1); }
            }
            const __m512 rd0_0 = _mm512_loadu_ps(W0.row_d.data() + r),      rc0_0 = _mm512_loadu_ps(W0.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
            const __m512 rd0_1 = _mm512_loadu_ps(W0.row_d.data() + r + 16), rc0_1 = _mm512_loadu_ps(W0.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
            auto store0 = [&](int c, __m512i a0, __m512i a1) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx0[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0_0, vdx), _mm512_fmadd_ps(rc0_0, vdx, vb0)));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd0_1, vdx), _mm512_fmadd_ps(rc0_1, vdx, vb1)));
            };
            store0(0, a00, a10); store0(1, a01, a11); store0(2, a02, a12); store0(3, a03, a13);
            store0(4, a04, a14); store0(5, a05, a15); store0(6, a06, a16); store0(7, a07, a17);

            // Half 1 (bwd) accumulated directly into Y[n..n+7, r..r+31] (stays hot in L1!)
            const int8_t * q0 = W1.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * q1 = q0 + blk_stride;
            a00 = _mm512_setzero_si512(); a01 = _mm512_setzero_si512(); a02 = _mm512_setzero_si512(); a03 = _mm512_setzero_si512();
            a04 = _mm512_setzero_si512(); a05 = _mm512_setzero_si512(); a06 = _mm512_setzero_si512(); a07 = _mm512_setzero_si512();
            a10 = _mm512_setzero_si512(); a11 = _mm512_setzero_si512(); a12 = _mm512_setzero_si512(); a13 = _mm512_setzero_si512();
            a14 = _mm512_setzero_si512(); a15 = _mm512_setzero_si512(); a16 = _mm512_setzero_si512(); a17 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q1 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_2[kb])); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_3[kb])); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_4[kb])); a04 = dpbusd_zmm(a04, vx, vw0); a14 = dpbusd_zmm(a14, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_5[kb])); a05 = dpbusd_zmm(a05, vx, vw0); a15 = dpbusd_zmm(a15, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_6[kb])); a06 = dpbusd_zmm(a06, vx, vw0); a16 = dpbusd_zmm(a16, vx, vw1); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1_7[kb])); a07 = dpbusd_zmm(a07, vx, vw0); a17 = dpbusd_zmm(a17, vx, vw1); }
            }
            const __m512 rd1_0 = _mm512_loadu_ps(W1.row_d.data() + r),      rc1_0 = _mm512_loadu_ps(W1.row_c.data() + r);
            const __m512 rd1_1 = _mm512_loadu_ps(W1.row_d.data() + r + 16), rc1_1 = _mm512_loadu_ps(W1.row_c.data() + r + 16);
            auto add1 = [&](int c, __m512i a0, __m512i a1) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx1[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd1_0, vdx), _mm512_fmadd_ps(rc1_0, vdx, _mm512_loadu_ps(yc))));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1_1, vdx), _mm512_fmadd_ps(rc1_1, vdx, _mm512_loadu_ps(yc + 16))));
            };
            add1(0, a00, a10); add1(1, a01, a11); add1(2, a02, a12); add1(3, a03, a13);
            add1(4, a04, a14); add1(5, a05, a15); add1(6, a06, a16); add1(7, a07, a17);
        }
    }
    for (; n < N; ++n) {
        const uint32_t * u0 = ux0 + static_cast<size_t>(n) * nk;
        const uint32_t * u1 = ux1 + static_cast<size_t>(n) * nk;
        const __m512 vdx0 = _mm512_set1_ps(dx0[n]);
        const __m512 vdx1 = _mm512_set1_ps(dx1[n]);
        for (int r = 0; r + 16 <= R; r += 16) {
            const int8_t * p0 = W0.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * q0 = W1.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                a0 = dpbusd_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(u0[kb])), _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off)));
                a1 = dpbusd_zmm(a1, _mm512_set1_epi32(static_cast<int32_t>(u1[kb])), _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q0 + off)));
            }
            const __m512 vb = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            const __m512 o0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(_mm512_loadu_ps(W0.row_d.data() + r), vdx0),
                                              _mm512_fmadd_ps(_mm512_loadu_ps(W0.row_c.data() + r), vdx0, vb));
            const __m512 o1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(_mm512_loadu_ps(W1.row_d.data() + r), vdx1),
                                              _mm512_fmadd_ps(_mm512_loadu_ps(W1.row_c.data() + r), vdx1, o0));
            _mm512_storeu_ps(Y + static_cast<size_t>(n) * R + r, o1);
        }
    }
}

// Dispatcher for pre-quantized Broadcast-VNNI512 GEMM (fast paths for exact 48x8 / 32x8 + general tail).
static void gemm_pack16_prequant_avx512(
    const Matrix &   W,
    const uint32_t * __restrict ux_all, // [N, C/4]
    const float *    __restrict dx_all, // [N]
    int              N,
    const float *    __restrict bias,
    float *          __restrict Y) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    const int nk = C >> 2;
    const size_t blk_stride = static_cast<size_t>(16) * C;

    int n = 0;
    if (N >= 8 && (R % 48) == 0) {
        const int n8 = N & ~7;
        gemm_pack16_48x8_avx512(W, ux_all, dx_all, n8, bias, Y);
        n = n8;
    } else if (N >= 8 && (R % 32) == 0) {
        const int n8 = N & ~7;
        gemm_pack16_32x8_avx512(W, ux_all, dx_all, n8, bias, Y);
        n = n8;
    }
    for (; n + 4 <= N; n += 4) {
        const uint32_t * u0 = ux_all + static_cast<size_t>(n + 0) * nk;
        const uint32_t * u1 = u0 + nk, * u2 = u1 + nk, * u3 = u2 + nk;
        int r = 0;
        for (; r + 48 <= R; r += 48) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride, * p2 = p1 + blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(), a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                const __m512i vw2 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); a20 = dpbusd_zmm(a20, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); a21 = dpbusd_zmm(a21, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u2[kb])); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); a22 = dpbusd_zmm(a22, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u3[kb])); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); a23 = dpbusd_zmm(a23, vx, vw2); }
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r),      rc0 = _mm512_loadu_ps(W.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
            const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16), rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
            const __m512 rd2 = _mm512_loadu_ps(W.row_d.data() + r + 32), rc2 = _mm512_loadu_ps(W.row_c.data() + r + 32), vb2 = bias ? _mm512_loadu_ps(bias + r + 32) : _mm512_setzero_ps();
            auto emit3 = [&](int c, __m512i a0, __m512i a1, __m512i a2) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx_all[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx), _mm512_fmadd_ps(rc0, vdx, vb0)));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx), _mm512_fmadd_ps(rc1, vdx, vb1)));
                _mm512_storeu_ps(yc + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_mul_ps(rd2, vdx), _mm512_fmadd_ps(rc2, vdx, vb2)));
            };
            emit3(0, a00, a10, a20); emit3(1, a01, a11, a21);
            emit3(2, a02, a12, a22); emit3(3, a03, a13, a23);
        }
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6)));
                a00 = dpbusd_zmm(a00, _mm512_set1_epi32(static_cast<int32_t>(u0[kb])), vw);
                a01 = dpbusd_zmm(a01, _mm512_set1_epi32(static_cast<int32_t>(u1[kb])), vw);
                a02 = dpbusd_zmm(a02, _mm512_set1_epi32(static_cast<int32_t>(u2[kb])), vw);
                a03 = dpbusd_zmm(a03, _mm512_set1_epi32(static_cast<int32_t>(u3[kb])), vw);
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r), rc0 = _mm512_loadu_ps(W.row_c.data() + r), vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            auto emit1 = [&](int c, __m512i a0) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx_all[n + c]);
                _mm512_storeu_ps(Y + static_cast<size_t>(n + c) * R + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx), _mm512_fmadd_ps(rc0, vdx, vb0)));
            };
            emit1(0, a00); emit1(1, a01); emit1(2, a02); emit1(3, a03);
        }
    }
    for (; n + 2 <= N; n += 2) {
        const uint32_t * u0 = ux_all + static_cast<size_t>(n + 0) * nk;
        const uint32_t * u1 = u0 + nk;
        int r = 0;
        for (; r + 48 <= R; r += 48) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride, * p2 = p1 + blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                const __m512i vw2 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off));
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0[kb])); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); a20 = dpbusd_zmm(a20, vx, vw2); }
                { const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u1[kb])); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); a21 = dpbusd_zmm(a21, vx, vw2); }
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r),      rc0 = _mm512_loadu_ps(W.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
            const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16), rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
            const __m512 rd2 = _mm512_loadu_ps(W.row_d.data() + r + 32), rc2 = _mm512_loadu_ps(W.row_c.data() + r + 32), vb2 = bias ? _mm512_loadu_ps(bias + r + 32) : _mm512_setzero_ps();
            auto emit3 = [&](int c, __m512i a0, __m512i a1, __m512i a2) noexcept {
                const __m512 vdx = _mm512_set1_ps(dx_all[n + c]);
                float * yc = Y + static_cast<size_t>(n + c) * R + r;
                _mm512_storeu_ps(yc,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx), _mm512_fmadd_ps(rc0, vdx, vb0)));
                _mm512_storeu_ps(yc + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx), _mm512_fmadd_ps(rc1, vdx, vb1)));
                _mm512_storeu_ps(yc + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), _mm512_mul_ps(rd2, vdx), _mm512_fmadd_ps(rc2, vdx, vb2)));
            };
            emit3(0, a00, a10, a20); emit3(1, a01, a11, a21);
        }
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6)));
                a00 = dpbusd_zmm(a00, _mm512_set1_epi32(static_cast<int32_t>(u0[kb])), vw);
                a01 = dpbusd_zmm(a01, _mm512_set1_epi32(static_cast<int32_t>(u1[kb])), vw);
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r), rc0 = _mm512_loadu_ps(W.row_c.data() + r), vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            const __m512 vdx0 = _mm512_set1_ps(dx_all[n + 0]), vdx1 = _mm512_set1_ps(dx_all[n + 1]);
            _mm512_storeu_ps(Y + static_cast<size_t>(n + 0) * R + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a00), _mm512_mul_ps(rd0, vdx0), _mm512_fmadd_ps(rc0, vdx0, vb0)));
            _mm512_storeu_ps(Y + static_cast<size_t>(n + 1) * R + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), _mm512_mul_ps(rd0, vdx1), _mm512_fmadd_ps(rc0, vdx1, vb0)));
        }
    }
    for (; n < N; ++n) {
        const uint32_t * u0 = ux_all + static_cast<size_t>(n) * nk;
        const __m512 vdx = _mm512_set1_ps(dx_all[n]);
        float * y0 = Y + static_cast<size_t>(n) * R;
        int r = 0;
        for (; r + 64 <= R; r += 64) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride, * p2 = p1 + blk_stride, * p3 = p2 + blk_stride;
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const __m512i vx = _mm512_set1_epi32(static_cast<int32_t>(u0[kb]));
                const size_t off = static_cast<size_t>(kb) << 6;
                a0 = dpbusd_zmm(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off)));
                a1 = dpbusd_zmm(a1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off)));
                a2 = dpbusd_zmm(a2, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off)));
                a3 = dpbusd_zmm(a3, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p3 + off)));
            }
            const __m512i accs[4] = {a0, a1, a2, a3};
            for (int s = 0; s < 4; ++s) {
                const int ro = r + s * 16;
                const __m512 rd = _mm512_loadu_ps(W.row_d.data() + ro), rc = _mm512_loadu_ps(W.row_c.data() + ro);
                const __m512 vb = bias ? _mm512_loadu_ps(bias + ro) : _mm512_setzero_ps();
                _mm512_storeu_ps(y0 + ro, _mm512_fmadd_ps(_mm512_cvtepi32_ps(accs[s]), _mm512_mul_ps(rd, vdx), _mm512_fmadd_ps(rc, vdx, vb)));
            }
        }
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a0 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                a0 = dpbusd_zmm(a0, _mm512_set1_epi32(static_cast<int32_t>(u0[kb])),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6))));
            }
            const __m512 rd = _mm512_loadu_ps(W.row_d.data() + r), rc = _mm512_loadu_ps(W.row_c.data() + r);
            const __m512 vb = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            _mm512_storeu_ps(y0 + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd, vdx), _mm512_fmadd_ps(rc, vdx, vb)));
        }
    }
}

// Fused division-free 64-dim GRU init (h_prev == 0, hh == 0) + optional cat store + in-register u8 quant.
// 2-way ILP (z, r) and (n0, n1) evaluation saturates dual FMA pipes!
static inline float gru_gates_init_64_quant_avx512(
    const float * __restrict ih,      // [192]
    const float * __restrict bias4,   // [256]
    float *       __restrict h_dst,   // [64]
    float *       __restrict cat_dst, // [64] or nullptr
    uint32_t *    __restrict ux_dst) noexcept {
    constexpr int H = 64;
    const float * bz  = bias4;
    const float * br  = bz + H;
    const float * bin = br + H;
    const float * bhn = bin + H;
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 vz[4], vr[4], vn[4], vh[4];
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        fast_sigmoid_pair_avx512(
            _mm512_add_ps(_mm512_loadu_ps(ih + i),     _mm512_loadu_ps(bz + i)),
            _mm512_add_ps(_mm512_loadu_ps(ih + H + i), _mm512_loadu_ps(br + i)),
            vz[j], vr[j]);
    }
    const __m512 pn0 = _mm512_fmadd_ps(vr[0], _mm512_loadu_ps(bhn +  0), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H +  0), _mm512_loadu_ps(bin +  0)));
    const __m512 pn1 = _mm512_fmadd_ps(vr[1], _mm512_loadu_ps(bhn + 16), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 16), _mm512_loadu_ps(bin + 16)));
    const __m512 pn2 = _mm512_fmadd_ps(vr[2], _mm512_loadu_ps(bhn + 32), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 32), _mm512_loadu_ps(bin + 32)));
    const __m512 pn3 = _mm512_fmadd_ps(vr[3], _mm512_loadu_ps(bhn + 48), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 48), _mm512_loadu_ps(bin + 48)));
    fast_tanh_pair_avx512(pn0, pn1, vn[0], vn[1]);
    fast_tanh_pair_avx512(pn2, pn3, vn[2], vn[3]);
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        vh[j] = _mm512_mul_ps(_mm512_sub_ps(one, vz[j]), vn[j]);
        _mm512_storeu_ps(h_dst + i, vh[j]);
        if (cat_dst) _mm512_storeu_ps(cat_dst + i, vh[j]);
    }
    return ux_dst ? quantize_4zmm_u8_avx512(vh[0], vh[1], vh[2], vh[3], ux_dst) : 0.0f;
}

// Fused division-free 64-dim GRU update + optional cat store + optional in-register u8 quant.
// 2-way ILP (z, r) and (n0, n1) evaluation saturates dual FMA pipes!
static inline float gru_gates_update_64_quant_avx512(
    const float * __restrict ih,      // [192]
    const float * __restrict hh,      // [192]
    const float * __restrict bias4,   // [256]
    float *       __restrict h_inout, // [64]
    float *       __restrict cat_dst, // [64] or nullptr
    uint32_t *    __restrict ux_dst) noexcept {
    constexpr int H = 64;
    const float * bz  = bias4;
    const float * br  = bz + H;
    const float * bin = br + H;
    const float * bhn = bin + H;
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 vz[4], vr[4], vn[4], vh[4];
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        fast_sigmoid_pair_avx512(
            _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(ih + i),     _mm512_loadu_ps(hh + i)),     _mm512_loadu_ps(bz + i)),
            _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(ih + H + i), _mm512_loadu_ps(hh + H + i)), _mm512_loadu_ps(br + i)),
            vz[j], vr[j]);
    }
    const __m512 pn0 = _mm512_fmadd_ps(vr[0], _mm512_add_ps(_mm512_loadu_ps(hh + 2 * H +  0), _mm512_loadu_ps(bhn +  0)), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H +  0), _mm512_loadu_ps(bin +  0)));
    const __m512 pn1 = _mm512_fmadd_ps(vr[1], _mm512_add_ps(_mm512_loadu_ps(hh + 2 * H + 16), _mm512_loadu_ps(bhn + 16)), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 16), _mm512_loadu_ps(bin + 16)));
    const __m512 pn2 = _mm512_fmadd_ps(vr[2], _mm512_add_ps(_mm512_loadu_ps(hh + 2 * H + 32), _mm512_loadu_ps(bhn + 32)), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 32), _mm512_loadu_ps(bin + 32)));
    const __m512 pn3 = _mm512_fmadd_ps(vr[3], _mm512_add_ps(_mm512_loadu_ps(hh + 2 * H + 48), _mm512_loadu_ps(bhn + 48)), _mm512_add_ps(_mm512_loadu_ps(ih + 2 * H + 48), _mm512_loadu_ps(bin + 48)));
    fast_tanh_pair_avx512(pn0, pn1, vn[0], vn[1]);
    fast_tanh_pair_avx512(pn2, pn3, vn[2], vn[3]);
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        const __m512 vh_old = _mm512_loadu_ps(h_inout + i);
        vh[j] = _mm512_fmadd_ps(_mm512_sub_ps(one, vz[j]), vn[j], _mm512_mul_ps(vz[j], vh_old));
        _mm512_storeu_ps(h_inout + i, vh[j]);
        if (cat_dst) _mm512_storeu_ps(cat_dst + i, vh[j]);
    }
    return ux_dst ? quantize_4zmm_u8_avx512(vh[0], vh[1], vh[2], vh[3], ux_dst) : 0.0f;
}

// OPT4 bias-folded GRU init (ih already includes bz/br/bin via GEMM epilogue!) + 82 dB deg-3 rcp14 gates.
static inline float gru_gates_init_64_quant_opt4_avx512(
    const float * __restrict ih,      // [192] with bz/br/bin pre-folded!
    const float * __restrict bhn,     // [64]
    float *       __restrict h_dst,   // [64]
    uint32_t *    __restrict ux_dst) noexcept {
    constexpr int H = 64;
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 vz[4], vr[4], vn[4], vh[4];
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        fast_sigmoid_pair_opt4_avx512(_mm512_loadu_ps(ih + i), _mm512_loadu_ps(ih + H + i), vz[j], vr[j]);
    }
    const __m512 pn0 = _mm512_fmadd_ps(vr[0], _mm512_loadu_ps(bhn +  0), _mm512_loadu_ps(ih + 2 * H +  0));
    const __m512 pn1 = _mm512_fmadd_ps(vr[1], _mm512_loadu_ps(bhn + 16), _mm512_loadu_ps(ih + 2 * H + 16));
    const __m512 pn2 = _mm512_fmadd_ps(vr[2], _mm512_loadu_ps(bhn + 32), _mm512_loadu_ps(ih + 2 * H + 32));
    const __m512 pn3 = _mm512_fmadd_ps(vr[3], _mm512_loadu_ps(bhn + 48), _mm512_loadu_ps(ih + 2 * H + 48));
    fast_tanh_pair_opt4_avx512(pn0, pn1, vn[0], vn[1]);
    fast_tanh_pair_opt4_avx512(pn2, pn3, vn[2], vn[3]);
    for (int j = 0; j < 4; ++j) {
        vh[j] = _mm512_mul_ps(_mm512_sub_ps(one, vz[j]), vn[j]);
        _mm512_storeu_ps(h_dst + j * 16, vh[j]);
    }
    return ux_dst ? quantize_4zmm_u8_avx512(vh[0], vh[1], vh[2], vh[3], ux_dst) : 0.0f;
}

// OPT4 zero-bias-load GRU update (ih has bz/br/bin folded, hh has bhn folded in GEMM epilogue!)
static inline float gru_gates_update_64_quant_opt4_avx512(
    const float * __restrict ih,      // [192] with bz/br/bin pre-folded!
    const float * __restrict hh,      // [192] with bhn pre-folded in [128..191]!
    float *       __restrict h_inout, // [64]
    uint32_t *    __restrict ux_dst) noexcept {
    constexpr int H = 64;
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 vz[4], vr[4], vn[4], vh[4];
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        fast_sigmoid_pair_opt4_avx512(
            _mm512_add_ps(_mm512_loadu_ps(ih + i),     _mm512_loadu_ps(hh + i)),
            _mm512_add_ps(_mm512_loadu_ps(ih + H + i), _mm512_loadu_ps(hh + H + i)),
            vz[j], vr[j]);
    }
    const __m512 pn0 = _mm512_fmadd_ps(vr[0], _mm512_loadu_ps(hh + 2 * H +  0), _mm512_loadu_ps(ih + 2 * H +  0));
    const __m512 pn1 = _mm512_fmadd_ps(vr[1], _mm512_loadu_ps(hh + 2 * H + 16), _mm512_loadu_ps(ih + 2 * H + 16));
    const __m512 pn2 = _mm512_fmadd_ps(vr[2], _mm512_loadu_ps(hh + 2 * H + 32), _mm512_loadu_ps(ih + 2 * H + 32));
    const __m512 pn3 = _mm512_fmadd_ps(vr[3], _mm512_loadu_ps(hh + 2 * H + 48), _mm512_loadu_ps(ih + 2 * H + 48));
    fast_tanh_pair_opt4_avx512(pn0, pn1, vn[0], vn[1]);
    fast_tanh_pair_opt4_avx512(pn2, pn3, vn[2], vn[3]);
    for (int j = 0; j < 4; ++j) {
        const int i = j * 16;
        const __m512 vh_old = _mm512_loadu_ps(h_inout + i);
        vh[j] = _mm512_fmadd_ps(_mm512_sub_ps(one, vz[j]), vn[j], _mm512_mul_ps(vz[j], vh_old));
        _mm512_storeu_ps(h_inout + i, vh[j]);
    }
    return ux_dst ? quantize_4zmm_u8_avx512(vh[0], vh[1], vh[2], vh[3], ux_dst) : 0.0f;
}

// Horizontally sum 4 ZMM int32 accumulators into a 4-float XMM [sum(p0), sum(p1), sum(p2), sum(p3)].
inline __m128 hsum4_epi32_zmm(__m512i p0, __m512i p1, __m512i p2, __m512i p3) noexcept {
    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(p0), _mm512_extracti32x8_epi32(p0, 1));
    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(p1), _mm512_extracti32x8_epi32(p1, 1));
    const __m256i s2 = _mm256_add_epi32(_mm512_castsi512_si256(p2), _mm512_extracti32x8_epi32(p2, 1));
    const __m256i s3 = _mm256_add_epi32(_mm512_castsi512_si256(p3), _mm512_extracti32x8_epi32(p3, 1));
    const __m256i h01 = _mm256_hadd_epi32(s0, s1);
    const __m256i h23 = _mm256_hadd_epi32(s2, s3);
    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1)));
}
#endif

#if defined(__AVX2__)
// Quantize entire vector x[n] (n % 32 == 0) into contiguous signed int8 [-127, 127] with single scale dx.
inline float quantize_act_row_s8_avx2(const float * x, int n, int8_t * qx) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask));
    }
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    const __m128 m64  = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    const __m128 m32  = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    const float amax  = _mm_cvtss_f32(m32);
    const float dx    = amax * (1.0f / 127.0f);
    const float inv   = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i cmin = _mm256_set1_epi8(-127);
    for (int i = 0; i < n; i += 32) {
        const __m256i i0  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i),      vinv));
        const __m256i i1  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8),  vinv));
        const __m256i i2  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 16), vinv));
        const __m256i i3  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 24), vinv));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i q32 = _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8), cmin);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(qx + i), q32);
    }
    return dx;
}

// Runtime AVX-512 VNNI512 Pack16 multi-versioning for portable -march=x86-64-v3 Linux/GCC/Clang builds!
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__AVX512VNNI__)
#define LLAMA_VOICE_DPDFNET_RT_AVX512 1

inline bool cpu_has_avx512_vnni_rt() noexcept {
    static const bool avail = []() noexcept -> bool {
        if (!env_flag_enabled("GGML_ARIFI_DPDFNET_RT_AVX512", true)) return false;
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vnni");
    }();
    return avail;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")))
static float quantize_act_row_u8_avx512_rt(const float * x, int n, uint8_t * ux) noexcept {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(x + i), abs_mask));
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    const float dx = amax * (1.0f / 127.0f);
    const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));
    for (int i = 0; i < n; i += 64) {
        const __m128i b0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i),      vinv)));
        const __m128i b1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv)));
        const __m128i b2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 32), vinv)));
        const __m128i b3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + 48), vinv)));
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
        const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(ux + i), _mm512_xor_si512(q64, bias80));
    }
    return dx;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")))
static void matvec_pack16_avx512_rt(const Matrix & W, const float * x, const float * bias, float * y) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    alignas(64) uint8_t ux[1024];
    const float dx = quantize_act_row_u8_avx512_rt(x, C, ux);
    const __m512 vdx = _mm512_set1_ps(dx);
    const int nk = C >> 2;
    const size_t blk_stride = static_cast<size_t>(16) * C;
    int r = 0;
    for (; r + 64 <= R; r += 64) {
        const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
        const int8_t * p1 = p0 + blk_stride;
        const int8_t * p2 = p1 + blk_stride;
        const int8_t * p3 = p2 + blk_stride;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int kb = 0; kb < nk; ++kb) {
            int32_t w4;
            std::memcpy(&w4, ux + (kb << 2), 4);
            const __m512i vx = _mm512_set1_epi32(w4);
            const size_t off = static_cast<size_t>(kb) << 6;
            a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off)));
            a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off)));
            a2 = _mm512_dpbusd_epi32(a2, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off)));
            a3 = _mm512_dpbusd_epi32(a3, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p3 + off)));
        }
        const __m512i accs[4] = {a0, a1, a2, a3};
        for (int s = 0; s < 4; ++s) {
            const int ro = r + s * 16;
            const __m512 rd = _mm512_loadu_ps(W.row_d.data() + ro);
            const __m512 rc = _mm512_loadu_ps(W.row_c.data() + ro);
            const __m512 vb = bias ? _mm512_loadu_ps(bias + ro) : _mm512_setzero_ps();
            _mm512_storeu_ps(y + ro, _mm512_fmadd_ps(_mm512_cvtepi32_ps(accs[s]), _mm512_mul_ps(rd, vdx),
                                                     _mm512_fmadd_ps(rc, vdx, vb)));
        }
    }
    for (; r + 16 <= R; r += 16) {
        const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
        __m512i a0 = _mm512_setzero_si512();
        for (int kb = 0; kb < nk; ++kb) {
            int32_t w4;
            std::memcpy(&w4, ux + (kb << 2), 4);
            const __m512i vx = _mm512_set1_epi32(w4);
            a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6))));
        }
        const __m512 rd = _mm512_loadu_ps(W.row_d.data() + r);
        const __m512 rc = _mm512_loadu_ps(W.row_c.data() + r);
        const __m512 vb = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
        _mm512_storeu_ps(y + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd, vdx),
                                                _mm512_fmadd_ps(rc, vdx, vb)));
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")))
static void gemm_pack16_avx512_rt(const Matrix & W, const float * X, int N, const float * bias, float * Y) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    alignas(64) uint8_t ux[8][1024];
    const int nk = C >> 2;
    const size_t blk_stride = static_cast<size_t>(16) * C;
    int n = 0;
    for (; n + 8 <= N; n += 8) {
        __m512 vdx[8];
        float * yn[8];
        for (int c = 0; c < 8; ++c) {
            vdx[c] = _mm512_set1_ps(quantize_act_row_u8_avx512_rt(X + static_cast<size_t>(n + c) * C, C, ux[c]));
            yn[c]  = Y + static_cast<size_t>(n + c) * R;
        }
        int r = 0;
        for (; r + 32 <= R; r += 32) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride;
            __m512i a0[8], a1[8];
            for (int c = 0; c < 8; ++c) { a0[c] = _mm512_setzero_si512(); a1[c] = _mm512_setzero_si512(); }
            for (int kb = 0; kb < nk; ++kb) {
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                const int k4 = kb << 2;
                for (int c = 0; c < 8; ++c) {
                    int32_t w4;
                    std::memcpy(&w4, ux[c] + k4, 4);
                    const __m512i vx = _mm512_set1_epi32(w4);
                    a0[c] = _mm512_dpbusd_epi32(a0[c], vx, vw0);
                    a1[c] = _mm512_dpbusd_epi32(a1[c], vx, vw1);
                }
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r),      rc0 = _mm512_loadu_ps(W.row_c.data() + r),      vb0 = bias ? _mm512_loadu_ps(bias + r)      : _mm512_setzero_ps();
            const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16), rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16), vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
            for (int c = 0; c < 8; ++c) {
                _mm512_storeu_ps(yn[c] + r,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0[c]), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
                _mm512_storeu_ps(yn[c] + r + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1[c]), _mm512_mul_ps(rd1, vdx[c]), _mm512_fmadd_ps(rc1, vdx[c], vb1)));
            }
        }
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a0[8];
            for (int c = 0; c < 8; ++c) a0[c] = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6)));
                const int k4 = kb << 2;
                for (int c = 0; c < 8; ++c) {
                    int32_t w4;
                    std::memcpy(&w4, ux[c] + k4, 4);
                    a0[c] = _mm512_dpbusd_epi32(a0[c], _mm512_set1_epi32(w4), vw0);
                }
            }
            const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r), rc0 = _mm512_loadu_ps(W.row_c.data() + r), vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            for (int c = 0; c < 8; ++c) {
                _mm512_storeu_ps(yn[c] + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0[c]), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
            }
        }
    }
    for (; n < N; ++n) {
        matvec_pack16_avx512_rt(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R);
    }
}
#endif // LLAMA_VOICE_DPDFNET_RT_AVX512
#endif // __AVX2__

#if defined(__ARM_NEON)
inline float quantize_act_row_s8_neon(const float * x, int n, int8_t * qx) noexcept {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    }
    const float amax = vmaxvq_f32(vmax);
    const float dx   = amax * (1.0f / 127.0f);
    const float inv  = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int8x16_t cmin   = vdupq_n_s8(-127);
    for (int i = 0; i < n; i += 16) {
        const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i),      vinv));
        const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4),  vinv));
        const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8),  vinv));
        const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        const int8x16_t q16 = vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), cmin);
        vst1q_s8(qx + i, q16);
    }
    return dx;
}
#endif

// y[rows] = W[rows, cols] * x[cols] + (bias ? bias[rows] : 0)
// Supports both F32 and Q8_0 (with AVX-512 VNNI 512-bit per-row / per-block / AVX2 / NEON).
void matvec_add(
    const Matrix & W,
    const float *  x,
    const float *  bias,
    float *        y,
    bool           use_vnni   = true,
    bool           use_row_q8 = true) noexcept {
    const int R = W.rows;
    const int C = W.cols;
    if (!W.is_q8) {
        int r = 0;
        for (; r + 4 <= R; r += 4) {
            const float * w0 = W.f32.data() + static_cast<size_t>(r) * C;
            const float * w1 = w0 + C;
            const float * w2 = w1 + C;
            const float * w3 = w2 + C;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            int c = 0;
            for (; c + 16 <= C; c += 16) {
                const __m512 vx = _mm512_loadu_ps(x + c);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), vx, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
            for (; c < C; ++c) {
                const float xv = x[c];
                s0 += w0[c] * xv; s1 += w1[c] * xv; s2 += w2[c] * xv; s3 += w3[c] * xv;
            }
#else
            float s0 = dot_f32(w0, x, C), s1 = dot_f32(w1, x, C);
            float s2 = dot_f32(w2, x, C), s3 = dot_f32(w3, x, C);
#endif
            if (bias) {
                s0 += bias[r]; s1 += bias[r + 1]; s2 += bias[r + 2]; s3 += bias[r + 3];
            }
            y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
        }
        for (; r < R; ++r) {
            float s = dot_f32(W.f32.data() + static_cast<size_t>(r) * C, x, C);
            if (bias) s += bias[r];
            y[r] = s;
        }
        return;
    }

    // Q8_0 path
    const int nb = C >> 5;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    // Ultra-fast 16-row packed Broadcast-VNNI512 matvec: ZERO horizontal reductions!
    if (use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(64) uint8_t ux[1024];
        const float dx = quantize_act_row_u8_avx512(x, C, ux);
        const __m512 vdx = _mm512_set1_ps(dx);
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;

        int r = 0;
        for (; r + 64 <= R; r += 64) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            const int8_t * p1 = p0 + blk_stride;
            const int8_t * p2 = p1 + blk_stride;
            const int8_t * p3 = p2 + blk_stride;
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                int32_t w4;
                std::memcpy(&w4, ux + (kb << 2), 4);
                const __m512i vx = _mm512_set1_epi32(w4);
                const size_t off = static_cast<size_t>(kb) << 6;
                a0 = dpbusd_zmm(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off)));
                a1 = dpbusd_zmm(a1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off)));
                a2 = dpbusd_zmm(a2, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p2 + off)));
                a3 = dpbusd_zmm(a3, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p3 + off)));
            }
            auto store16 = [&](int ro, __m512i a) noexcept {
                const __m512 rd = _mm512_loadu_ps(W.row_d.data() + ro);
                const __m512 rc = _mm512_loadu_ps(W.row_c.data() + ro);
                const __m512 vb = bias ? _mm512_loadu_ps(bias + ro) : _mm512_setzero_ps();
                const __m512 o  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_mul_ps(rd, vdx),
                                                  _mm512_fmadd_ps(rc, vdx, vb));
                _mm512_storeu_ps(y + ro, o);
            };
            store16(r,      a0);
            store16(r + 16, a1);
            store16(r + 32, a2);
            store16(r + 48, a3);
        }
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m512i a0 = _mm512_setzero_si512();
            for (int kb = 0; kb < nk; ++kb) {
                int32_t w4;
                std::memcpy(&w4, ux + (kb << 2), 4);
                const __m512i vx = _mm512_set1_epi32(w4);
                const size_t off = static_cast<size_t>(kb) << 6;
                a0 = dpbusd_zmm(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off)));
            }
            const __m512 rd = _mm512_loadu_ps(W.row_d.data() + r);
            const __m512 rc = _mm512_loadu_ps(W.row_c.data() + r);
            const __m512 vb = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
            _mm512_storeu_ps(y + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd, vdx),
                                                    _mm512_fmadd_ps(rc, vdx, vb)));
        }
        return;
    }

    // Fast 512-bit AVX-512 VNNI per-row kernel (zero hadd inside K loop!)
    if (use_vnni && use_row_q8 && !W.row_q8.empty() && C <= 1024) {
        alignas(64) uint8_t ux[1024];
        const float dx = quantize_act_row_u8_avx512(x, C, ux);
        const __m128 vdx = _mm_set1_ps(dx);

        int r = 0;
        for (; r + 4 <= R; r += 4) {
            const int8_t * q0 = W.row_q8.data() + static_cast<size_t>(r) * C;
            const int8_t * q1 = q0 + C;
            const int8_t * q2 = q1 + C;
            const int8_t * q3 = q2 + C;
            __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
            __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
            for (int k = 0; k < C; k += 64) {
                const __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux + k));
                p0 = _mm512_dpbusd_epi32(p0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q0 + k)));
                p1 = _mm512_dpbusd_epi32(p1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q1 + k)));
                p2 = _mm512_dpbusd_epi32(p2, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q2 + k)));
                p3 = _mm512_dpbusd_epi32(p3, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q3 + k)));
            }
            const __m128 pf = hsum4_epi32_zmm(p0, p1, p2, p3);
            const __m128 vd = _mm_mul_ps(_mm_loadu_ps(W.row_d.data() + r), vdx);
            const __m128 vc = _mm_mul_ps(_mm_loadu_ps(W.row_c.data() + r), vdx);
            __m128 acc = _mm_fmadd_ps(pf, vd, vc);
            if (bias) acc = _mm_add_ps(acc, _mm_loadu_ps(bias + r));
            _mm_storeu_ps(y + r, acc);
        }
        for (; r < R; ++r) {
            const int8_t * qr = W.row_q8.data() + static_cast<size_t>(r) * C;
            __m512i p = _mm512_setzero_si512();
            for (int k = 0; k < C; k += 64) {
                p = _mm512_dpbusd_epi32(p,
                                        _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux + k)),
                                        _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qr + k)));
            }
            const int32_t sum = _mm512_reduce_add_epi32(p);
            y[r] = (static_cast<float>(sum) * W.row_d[r] + W.row_c[r]) * dx + (bias ? bias[r] : 0.0f);
        }
        return;
    }

    if (use_vnni && C <= 1024) {
        alignas(64) uint8_t ux[1024];
        alignas(64) float   dx[32];
        quantize_act_q8(x, C, ux, nullptr, dx);

        int r = 0;
        for (; r + 4 <= R; r += 4) {
            const int8_t * q0 = W.q8.data() + static_cast<size_t>(r) * C;
            const int8_t * q1 = q0 + C;
            const int8_t * q2 = q1 + C;
            const int8_t * q3 = q2 + C;
            const float *  d0 = W.d8.data() + static_cast<size_t>(r) * nb;
            const float *  d1 = d0 + nb;
            const float *  d2 = d1 + nb;
            const float *  d3 = d2 + nb;
            const float *  c0 = W.c8.data() + static_cast<size_t>(r) * nb;
            const float *  c1 = c0 + nb;
            const float *  c2 = c1 + nb;
            const float *  c3 = c2 + nb;

            __m128 acc = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux + (b << 5)));
                const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + (b << 5))));
                const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + (b << 5))));
                const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2 + (b << 5))));
                const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q3 + (b << 5))));
                // Horizontal sum of 4 ymm int32 vectors into one xmm [s0, s1, s2, s3]
                const __m256i h01 = _mm256_hadd_epi32(p0, p1);
                const __m256i h23 = _mm256_hadd_epi32(p2, p3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i lo = _mm256_castsi256_si128(h0123);
                const __m128i hi = _mm256_extracti128_si256(h0123, 1);
                const __m128  pf = _mm_cvtepi32_ps(_mm_add_epi32(lo, hi));
                const float dxb = dx[b];
                const __m128 vd = _mm_set_ps(d3[b] * dxb, d2[b] * dxb, d1[b] * dxb, d0[b] * dxb);
                const __m128 vc = _mm_set_ps(c3[b] * dxb, c2[b] * dxb, c1[b] * dxb, c0[b] * dxb);
                acc = _mm_fmadd_ps(pf, vd, _mm_add_ps(acc, vc));
            }
            _mm_storeu_ps(y + r, acc);
        }
        for (; r < R; ++r) {
            const int8_t * qr = W.q8.data() + static_cast<size_t>(r) * C;
            const float *  dr = W.d8.data() + static_cast<size_t>(r) * nb;
            const float *  cr = W.c8.data() + static_cast<size_t>(r) * nb;
            float s = bias ? bias[r] : 0.0f;
            for (int b = 0; b < nb; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux + (b << 5)));
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vx, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qr + (b << 5))));
                alignas(32) int32_t tmp[8];
                _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), p);
                const int32_t sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
                s += (static_cast<float>(sum) * dr[b] + cr[b]) * dx[b];
            }
            y[r] = s;
        }
        return;
    }
#elif defined(__AVX2__)
#if defined(LLAMA_VOICE_DPDFNET_RT_AVX512)
    if (use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024 && cpu_has_avx512_vnni_rt()) {
        matvec_pack16_avx512_rt(W, x, bias, y);
        return;
    }
#endif
    // Fast AVX2 16-row Broadcast-Pack16 matvec (ZERO horizontal reductions, full 8-bit signed precision!)
    if (use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(32) int8_t qx[1024];
        const float dx = quantize_act_row_s8_avx2(x, C, qx);
        const __m256 vdx = _mm256_set1_ps(dx);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;

        int r = 0;
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            __m256i a_lo = _mm256_setzero_si256();
            __m256i a_hi = _mm256_setzero_si256();
            for (int kb = 0; kb < nk; ++kb) {
                int32_t w4;
                std::memcpy(&w4, qx + (kb << 2), 4);
                const __m256i vx = _mm256_set1_epi32(w4);
                const size_t off = static_cast<size_t>(kb) << 6;
                const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + off));
                const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + off + 32));
                const __m256i d0  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(vx, vw0)), ones16);
                const __m256i d1  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(vx, vw1)), ones16);
                a_lo = _mm256_add_epi32(a_lo, d0);
                a_hi = _mm256_add_epi32(a_hi, d1);
            }
            const __m256 vb0 = bias ? _mm256_loadu_ps(bias + r)     : _mm256_setzero_ps();
            const __m256 vb1 = bias ? _mm256_loadu_ps(bias + r + 8) : _mm256_setzero_ps();
            _mm256_storeu_ps(y + r,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo), _mm256_mul_ps(_mm256_loadu_ps(W.row_d.data() + r),     vdx), vb0));
            _mm256_storeu_ps(y + r + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi), _mm256_mul_ps(_mm256_loadu_ps(W.row_d.data() + r + 8), vdx), vb1));
        }
        return;
    }
    if (use_vnni && C <= 1024) {
        alignas(32) int8_t qx[1024];
        alignas(32) float  dx[32];
        quantize_act_q8(x, C, nullptr, qx, dx);
        const __m256i ones16 = _mm256_set1_epi16(1);

        int r = 0;
        for (; r + 4 <= R; r += 4) {
            const int8_t * q0 = W.q8.data() + static_cast<size_t>(r) * C;
            const int8_t * q1 = q0 + C;
            const int8_t * q2 = q1 + C;
            const int8_t * q3 = q2 + C;
            const float *  d0 = W.d8.data() + static_cast<size_t>(r) * nb;
            const float *  d1 = d0 + nb;
            const float *  d2 = d1 + nb;
            const float *  d3 = d2 + nb;

            __m128 acc = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx + (b << 5)));
                auto blk_dot = [&](const int8_t * qw) -> __m256i {
                    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qw));
                    const __m256i aw = _mm256_sign_epi8(vw, vw);
                    const __m256i sx = _mm256_sign_epi8(vx, vw);
                    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
                };
                const __m256i p0 = blk_dot(q0 + (b << 5));
                const __m256i p1 = blk_dot(q1 + (b << 5));
                const __m256i p2 = blk_dot(q2 + (b << 5));
                const __m256i p3 = blk_dot(q3 + (b << 5));
                const __m256i h01 = _mm256_hadd_epi32(p0, p1);
                const __m256i h23 = _mm256_hadd_epi32(p2, p3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i lo = _mm256_castsi256_si128(h0123);
                const __m128i hi = _mm256_extracti128_si256(h0123, 1);
                const __m128  pf = _mm_cvtepi32_ps(_mm_add_epi32(lo, hi));
                const float dxb = dx[b];
                const __m128 vd = _mm_set_ps(d3[b] * dxb, d2[b] * dxb, d1[b] * dxb, d0[b] * dxb);
                acc = _mm_fmadd_ps(pf, vd, acc);
            }
            _mm_storeu_ps(y + r, acc);
        }
        for (; r < R; ++r) {
            const int8_t * qr = W.q8.data() + static_cast<size_t>(r) * C;
            const float *  dr = W.d8.data() + static_cast<size_t>(r) * nb;
            float s = bias ? bias[r] : 0.0f;
            for (int b = 0; b < nb; ++b) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qx + (b << 5)));
                const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qr + (b << 5)));
                const __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)), ones16);
                alignas(32) int32_t tmp[8];
                _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), p);
                const int32_t sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
                s += static_cast<float>(sum) * dr[b] * dx[b];
            }
            y[r] = s;
        }
        return;
    }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    // Ultra-fast ARM64 NEON SDOT Broadcast-Pack16 matvec (ZERO horizontal reductions, Apple Silicon M1-M4 / RPi5!)
    if (use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(16) int8_t qx[1024];
        const float dx = quantize_act_row_s8_neon(x, C, qx);
        const float32x4_t vdx = vdupq_n_f32(dx);
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;
        int r = 0;
        for (; r + 16 <= R; r += 16) {
            const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            for (int kb = 0; kb < nk; ++kb) {
                int32_t w4;
                std::memcpy(&w4, qx + (kb << 2), 4);
                const int8x16_t vx = vreinterpretq_s8_s32(vdupq_n_s32(w4));
                const size_t off = static_cast<size_t>(kb) << 6;
                a0 = vdotq_s32(a0, vld1q_s8(p0 + off + 0),  vx);
                a1 = vdotq_s32(a1, vld1q_s8(p0 + off + 16), vx);
                a2 = vdotq_s32(a2, vld1q_s8(p0 + off + 32), vx);
                a3 = vdotq_s32(a3, vld1q_s8(p0 + off + 48), vx);
            }
            auto emit4 = [&](int ro, int32x4_t a) noexcept {
                const float32x4_t sc = vmulq_f32(vld1q_f32(W.row_d.data() + ro), vdx);
                const float32x4_t vb = bias ? vld1q_f32(bias + ro) : vdupq_n_f32(0.0f);
                vst1q_f32(y + ro, vfmaq_f32(vb, vcvtq_f32_s32(a), sc));
            };
            emit4(r, a0); emit4(r + 4, a1); emit4(r + 8, a2); emit4(r + 12, a3);
        }
        return;
    }
#endif

    // Portable Q8_0 x F32 FMA fallback (AVX-512F or scalar/NEON)
    (void)use_vnni;
    (void)use_row_q8;
    for (int r = 0; r < R; ++r) {
        const int8_t * qr = W.q8.data() + static_cast<size_t>(r) * C;
        const float *  dr = W.d8.data() + static_cast<size_t>(r) * nb;
        float s = bias ? bias[r] : 0.0f;
#if defined(__AVX512F__)
        s += dot_q8_f32_avx512(qr, dr, x, C);
#else
        for (int b = 0; b < nb; ++b) {
            const int8_t * qb = qr + (b << 5);
            const float *  xb = x  + (b << 5);
            float p = 0.0f;
            for (int k = 0; k < 32; ++k) p += static_cast<float>(qb[k]) * xb[k];
            s += p * dr[b];
        }
#endif
        y[r] = s;
    }
}

// Multi-column GEMM: Y[N, R] = X[N, C] * W^T + bias (each row of X is length C, output row length R).
// Uses 4x4 register-tiled 512-bit AVX-512 VNNI (16 ZMM accumulators, zero inner-loop hadd) when enabled!
void gemm_nt_add(
    const Matrix & W,
    const float *  X,   // [N, C]
    int            N,
    const float *  bias,
    float *        Y,   // [N, R]
    bool           use_vnni   = true,
    bool           use_row_q8 = true) noexcept {
    if (N <= 1) {
        if (N == 1) matvec_add(W, X, bias, Y, use_vnni, use_row_q8);
        return;
    }
    const int R = W.rows;
    const int C = W.cols;

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    // Ultra-fast 32-row x 8-col packed Broadcast-VNNI512 GEMM (16 ZMM accumulators, ZERO horizontal reductions!)
    if (W.is_q8 && use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(64) uint8_t ux[8][1024];
        float dx[8];
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;

        int n = 0;
        for (; n + 8 <= N; n += 8) {
            __m512 vdx[8];
            float * yn[8];
            for (int c = 0; c < 8; ++c) {
                dx[c]  = quantize_act_row_u8_avx512(X + static_cast<size_t>(n + c) * C, C, ux[c]);
                vdx[c] = _mm512_set1_ps(dx[c]);
                yn[c]  = Y + static_cast<size_t>(n + c) * R;
            }
            int r = 0;
            for (; r + 32 <= R; r += 32) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                const int8_t * p1 = p0 + blk_stride;
                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                __m512i a04 = _mm512_setzero_si512(), a05 = _mm512_setzero_si512(), a06 = _mm512_setzero_si512(), a07 = _mm512_setzero_si512();
                __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
                __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512(), a16 = _mm512_setzero_si512(), a17 = _mm512_setzero_si512();
                for (int kb = 0; kb < nk; ++kb) {
                    const size_t off = static_cast<size_t>(kb) << 6;
                    const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                    const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, ux[0] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a00 = dpbusd_zmm(a00, vx, vw0); a10 = dpbusd_zmm(a10, vx, vw1); }
                    std::memcpy(&w4, ux[1] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a01 = dpbusd_zmm(a01, vx, vw0); a11 = dpbusd_zmm(a11, vx, vw1); }
                    std::memcpy(&w4, ux[2] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a02 = dpbusd_zmm(a02, vx, vw0); a12 = dpbusd_zmm(a12, vx, vw1); }
                    std::memcpy(&w4, ux[3] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a03 = dpbusd_zmm(a03, vx, vw0); a13 = dpbusd_zmm(a13, vx, vw1); }
                    std::memcpy(&w4, ux[4] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a04 = dpbusd_zmm(a04, vx, vw0); a14 = dpbusd_zmm(a14, vx, vw1); }
                    std::memcpy(&w4, ux[5] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a05 = dpbusd_zmm(a05, vx, vw0); a15 = dpbusd_zmm(a15, vx, vw1); }
                    std::memcpy(&w4, ux[6] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a06 = dpbusd_zmm(a06, vx, vw0); a16 = dpbusd_zmm(a16, vx, vw1); }
                    std::memcpy(&w4, ux[7] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a07 = dpbusd_zmm(a07, vx, vw0); a17 = dpbusd_zmm(a17, vx, vw1); }
                }
                const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r);
                const __m512 rc0 = _mm512_loadu_ps(W.row_c.data() + r);
                const __m512 vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
                const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16);
                const __m512 rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16);
                const __m512 vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
                auto emit = [&](int c, __m512i a0, __m512i a1) noexcept {
                    _mm512_storeu_ps(yn[c] + r,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
                    _mm512_storeu_ps(yn[c] + r + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx[c]), _mm512_fmadd_ps(rc1, vdx[c], vb1)));
                };
                emit(0, a00, a10); emit(1, a01, a11); emit(2, a02, a12); emit(3, a03, a13);
                emit(4, a04, a14); emit(5, a05, a15); emit(6, a06, a16); emit(7, a07, a17);
            }
            for (; r + 16 <= R; r += 16) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                __m512i a04 = _mm512_setzero_si512(), a05 = _mm512_setzero_si512(), a06 = _mm512_setzero_si512(), a07 = _mm512_setzero_si512();
                for (int kb = 0; kb < nk; ++kb) {
                    const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6)));
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, ux[0] + k4, 4); a00 = _mm512_dpbusd_epi32(a00, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[1] + k4, 4); a01 = _mm512_dpbusd_epi32(a01, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[2] + k4, 4); a02 = _mm512_dpbusd_epi32(a02, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[3] + k4, 4); a03 = _mm512_dpbusd_epi32(a03, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[4] + k4, 4); a04 = _mm512_dpbusd_epi32(a04, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[5] + k4, 4); a05 = _mm512_dpbusd_epi32(a05, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[6] + k4, 4); a06 = _mm512_dpbusd_epi32(a06, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[7] + k4, 4); a07 = _mm512_dpbusd_epi32(a07, _mm512_set1_epi32(w4), vw0);
                }
                const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r);
                const __m512 rc0 = _mm512_loadu_ps(W.row_c.data() + r);
                const __m512 vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
                auto emit1 = [&](int c, __m512i a0) noexcept {
                    _mm512_storeu_ps(yn[c] + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
                };
                emit1(0, a00); emit1(1, a01); emit1(2, a02); emit1(3, a03);
                emit1(4, a04); emit1(5, a05); emit1(6, a06); emit1(7, a07);
            }
        }
        for (; n + 4 <= N; n += 4) {
            __m512 vdx[4];
            float * yn[4];
            for (int c = 0; c < 4; ++c) {
                dx[c]  = quantize_act_row_u8_avx512(X + static_cast<size_t>(n + c) * C, C, ux[c]);
                vdx[c] = _mm512_set1_ps(dx[c]);
                yn[c]  = Y + static_cast<size_t>(n + c) * R;
            }
            int r = 0;
            for (; r + 32 <= R; r += 32) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                const int8_t * p1 = p0 + blk_stride;
                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
                for (int kb = 0; kb < nk; ++kb) {
                    const size_t off = static_cast<size_t>(kb) << 6;
                    const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + off));
                    const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p1 + off));
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, ux[0] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a00 = _mm512_dpbusd_epi32(a00, vx, vw0); a10 = _mm512_dpbusd_epi32(a10, vx, vw1); }
                    std::memcpy(&w4, ux[1] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a01 = _mm512_dpbusd_epi32(a01, vx, vw0); a11 = _mm512_dpbusd_epi32(a11, vx, vw1); }
                    std::memcpy(&w4, ux[2] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a02 = _mm512_dpbusd_epi32(a02, vx, vw0); a12 = _mm512_dpbusd_epi32(a12, vx, vw1); }
                    std::memcpy(&w4, ux[3] + k4, 4); { __m512i vx = _mm512_set1_epi32(w4); a03 = _mm512_dpbusd_epi32(a03, vx, vw0); a13 = _mm512_dpbusd_epi32(a13, vx, vw1); }
                }
                const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r);
                const __m512 rc0 = _mm512_loadu_ps(W.row_c.data() + r);
                const __m512 vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
                const __m512 rd1 = _mm512_loadu_ps(W.row_d.data() + r + 16);
                const __m512 rc1 = _mm512_loadu_ps(W.row_c.data() + r + 16);
                const __m512 vb1 = bias ? _mm512_loadu_ps(bias + r + 16) : _mm512_setzero_ps();
                auto emit = [&](int c, __m512i a0, __m512i a1) noexcept {
                    _mm512_storeu_ps(yn[c] + r,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
                    _mm512_storeu_ps(yn[c] + r + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(rd1, vdx[c]), _mm512_fmadd_ps(rc1, vdx[c], vb1)));
                };
                emit(0, a00, a10); emit(1, a01, a11); emit(2, a02, a12); emit(3, a03, a13);
            }
            for (; r + 16 <= R; r += 16) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                for (int kb = 0; kb < nk; ++kb) {
                    const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p0 + (static_cast<size_t>(kb) << 6)));
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, ux[0] + k4, 4); a00 = _mm512_dpbusd_epi32(a00, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[1] + k4, 4); a01 = _mm512_dpbusd_epi32(a01, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[2] + k4, 4); a02 = _mm512_dpbusd_epi32(a02, _mm512_set1_epi32(w4), vw0);
                    std::memcpy(&w4, ux[3] + k4, 4); a03 = _mm512_dpbusd_epi32(a03, _mm512_set1_epi32(w4), vw0);
                }
                const __m512 rd0 = _mm512_loadu_ps(W.row_d.data() + r);
                const __m512 rc0 = _mm512_loadu_ps(W.row_c.data() + r);
                const __m512 vb0 = bias ? _mm512_loadu_ps(bias + r) : _mm512_setzero_ps();
                auto emit1 = [&](int c, __m512i a0) noexcept {
                    _mm512_storeu_ps(yn[c] + r, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(rd0, vdx[c]), _mm512_fmadd_ps(rc0, vdx[c], vb0)));
                };
                emit1(0, a00); emit1(1, a01); emit1(2, a02); emit1(3, a03);
            }
        }
        for (; n < N; ++n) {
            matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
        }
        return;
    }

    // 4-row x 4-col 512-bit AVX-512 VNNI register-tiled kernel (zero hadd inside K loop!)
    if (W.is_q8 && use_vnni && use_row_q8 && !W.row_q8.empty() && C <= 1024) {
        alignas(64) uint8_t ux[4][1024];
        float dx[4];
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            for (int k = 0; k < 4; ++k) {
                dx[k] = quantize_act_row_u8_avx512(X + static_cast<size_t>(n + k) * C, C, ux[k]);
            }
            const __m128 vdx0 = _mm_set1_ps(dx[0]);
            const __m128 vdx1 = _mm_set1_ps(dx[1]);
            const __m128 vdx2 = _mm_set1_ps(dx[2]);
            const __m128 vdx3 = _mm_set1_ps(dx[3]);

            float * y0 = Y + static_cast<size_t>(n) * R;
            float * y1 = y0 + R;
            float * y2 = y1 + R;
            float * y3 = y2 + R;

            int r = 0;
            for (; r + 4 <= R; r += 4) {
                const int8_t * q0 = W.row_q8.data() + static_cast<size_t>(r) * C;
                const int8_t * q1 = q0 + C;
                const int8_t * q2 = q1 + C;
                const int8_t * q3 = q2 + C;

                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(), a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
                __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(), a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
                __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(), a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
                __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512(), a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();

                for (int k = 0; k < C; k += 64) {
                    const __m512i vx0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[0] + k));
                    const __m512i vx1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[1] + k));
                    const __m512i vx2 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[2] + k));
                    const __m512i vx3 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[3] + k));

                    const __m512i vw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q0 + k));
                    const __m512i vw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q1 + k));
                    const __m512i vw2 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q2 + k));
                    const __m512i vw3 = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(q3 + k));

                    a00 = _mm512_dpbusd_epi32(a00, vx0, vw0); a10 = _mm512_dpbusd_epi32(a10, vx0, vw1);
                    a20 = _mm512_dpbusd_epi32(a20, vx0, vw2); a30 = _mm512_dpbusd_epi32(a30, vx0, vw3);

                    a01 = _mm512_dpbusd_epi32(a01, vx1, vw0); a11 = _mm512_dpbusd_epi32(a11, vx1, vw1);
                    a21 = _mm512_dpbusd_epi32(a21, vx1, vw2); a31 = _mm512_dpbusd_epi32(a31, vx1, vw3);

                    a02 = _mm512_dpbusd_epi32(a02, vx2, vw0); a12 = _mm512_dpbusd_epi32(a12, vx2, vw1);
                    a22 = _mm512_dpbusd_epi32(a22, vx2, vw2); a32 = _mm512_dpbusd_epi32(a32, vx2, vw3);

                    a03 = _mm512_dpbusd_epi32(a03, vx3, vw0); a13 = _mm512_dpbusd_epi32(a13, vx3, vw1);
                    a23 = _mm512_dpbusd_epi32(a23, vx3, vw2); a33 = _mm512_dpbusd_epi32(a33, vx3, vw3);
                }

                const __m128 rd = _mm_loadu_ps(W.row_d.data() + r);
                const __m128 rc = _mm_loadu_ps(W.row_c.data() + r);
                const __m128 vb = bias ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();

                __m128 o0 = _mm_fmadd_ps(hsum4_epi32_zmm(a00, a10, a20, a30), _mm_mul_ps(rd, vdx0), _mm_fmadd_ps(rc, vdx0, vb));
                __m128 o1 = _mm_fmadd_ps(hsum4_epi32_zmm(a01, a11, a21, a31), _mm_mul_ps(rd, vdx1), _mm_fmadd_ps(rc, vdx1, vb));
                __m128 o2 = _mm_fmadd_ps(hsum4_epi32_zmm(a02, a12, a22, a32), _mm_mul_ps(rd, vdx2), _mm_fmadd_ps(rc, vdx2, vb));
                __m128 o3 = _mm_fmadd_ps(hsum4_epi32_zmm(a03, a13, a23, a33), _mm_mul_ps(rd, vdx3), _mm_fmadd_ps(rc, vdx3, vb));

                _mm_storeu_ps(y0 + r, o0);
                _mm_storeu_ps(y1 + r, o1);
                _mm_storeu_ps(y2 + r, o2);
                _mm_storeu_ps(y3 + r, o3);
            }
            for (; r < R; ++r) {
                const int8_t * qr = W.row_q8.data() + static_cast<size_t>(r) * C;
                __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
                __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
                for (int k = 0; k < C; k += 64) {
                    const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(qr + k));
                    p0 = _mm512_dpbusd_epi32(p0, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[0] + k)), vw);
                    p1 = _mm512_dpbusd_epi32(p1, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[1] + k)), vw);
                    p2 = _mm512_dpbusd_epi32(p2, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[2] + k)), vw);
                    p3 = _mm512_dpbusd_epi32(p3, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(ux[3] + k)), vw);
                }
                const __m128 pf = hsum4_epi32_zmm(p0, p1, p2, p3);
                const __m128 vdx4 = _mm_set_ps(dx[3], dx[2], dx[1], dx[0]);
                const __m128 out4 = _mm_fmadd_ps(pf, _mm_mul_ps(_mm_set1_ps(W.row_d[r]), vdx4),
                                                 _mm_fmadd_ps(_mm_set1_ps(W.row_c[r]), vdx4, bias ? _mm_set1_ps(bias[r]) : _mm_setzero_ps()));
                alignas(16) float tmp4[4];
                _mm_store_ps(tmp4, out4);
                y0[r] = tmp4[0]; y1[r] = tmp4[1]; y2[r] = tmp4[2]; y3[r] = tmp4[3];
            }
        }
        for (; n < N; ++n) {
            matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
        }
        return;
    }

    if (W.is_q8 && use_vnni && C <= 1024) {
        const int nb = C >> 5;
        // Quantize up to 4 columns at a time and reuse every loaded weight row 4x!
        alignas(64) uint8_t ux[4][1024];
        alignas(64) float   dx[4][32];
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            for (int k = 0; k < 4; ++k) {
                quantize_act_q8(X + static_cast<size_t>(n + k) * C, C, ux[k], nullptr, dx[k]);
            }
            float * y0 = Y + static_cast<size_t>(n) * R;
            float * y1 = y0 + R;
            float * y2 = y1 + R;
            float * y3 = y2 + R;
            for (int r = 0; r < R; ++r) {
                const int8_t * qr = W.q8.data() + static_cast<size_t>(r) * C;
                const float *  dr = W.d8.data() + static_cast<size_t>(r) * nb;
                const float *  cr = W.c8.data() + static_cast<size_t>(r) * nb;
                __m128 acc = bias ? _mm_set1_ps(bias[r]) : _mm_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qr + (b << 5)));
                    const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux[0] + (b << 5))), vw);
                    const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux[1] + (b << 5))), vw);
                    const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux[2] + (b << 5))), vw);
                    const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ux[3] + (b << 5))), vw);
                    const __m256i h01 = _mm256_hadd_epi32(p0, p1);
                    const __m256i h23 = _mm256_hadd_epi32(p2, p3);
                    const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                    const __m128i lo = _mm256_castsi256_si128(h0123);
                    const __m128i hi = _mm256_extracti128_si256(h0123, 1);
                    const __m128  pf = _mm_cvtepi32_ps(_mm_add_epi32(lo, hi));
                    const __m128 vdx = _mm_set_ps(dx[3][b], dx[2][b], dx[1][b], dx[0][b]);
                    const __m128 vd  = _mm_mul_ps(_mm_set1_ps(dr[b]), vdx);
                    const __m128 vc  = _mm_mul_ps(_mm_set1_ps(cr[b]), vdx);
                    acc = _mm_fmadd_ps(pf, vd, _mm_add_ps(acc, vc));
                }
                alignas(16) float out4[4];
                _mm_store_ps(out4, acc);
                y0[r] = out4[0]; y1[r] = out4[1]; y2[r] = out4[2]; y3[r] = out4[3];
            }
        }
        for (; n < N; ++n) {
            matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
        }
        return;
    }
#elif defined(__AVX2__)
#if defined(LLAMA_VOICE_DPDFNET_RT_AVX512)
    if (W.is_q8 && use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024 && cpu_has_avx512_vnni_rt()) {
        gemm_pack16_avx512_rt(W, X, N, bias, Y);
        return;
    }
#endif
    // Fast AVX2 16-row x 4-col Broadcast-Pack16 GEMM (8 YMM accumulators, ZERO horizontal reductions!)
    if (W.is_q8 && use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(32) int8_t qx[4][1024];
        const __m256i ones16 = _mm256_set1_epi16(1);
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;

        int n = 0;
        for (; n + 4 <= N; n += 4) {
            __m256 vdx[4];
            float * yn[4];
            for (int c = 0; c < 4; ++c) {
                vdx[c] = _mm256_set1_ps(quantize_act_row_s8_avx2(X + static_cast<size_t>(n + c) * C, C, qx[c]));
                yn[c]  = Y + static_cast<size_t>(n + c) * R;
            }
            for (int r = 0; r + 16 <= R; r += 16) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
                __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
                for (int kb = 0; kb < nk; ++kb) {
                    const size_t off = static_cast<size_t>(kb) << 6;
                    const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + off));
                    const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0 + off + 32));
                    const __m256i aw0 = _mm256_abs_epi8(vw0);
                    const __m256i aw1 = _mm256_abs_epi8(vw1);
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, qx[0] + k4, 4); { __m256i vx = _mm256_set1_epi32(w4); a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx, vw0)), ones16)); a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx, vw1)), ones16)); }
                    std::memcpy(&w4, qx[1] + k4, 4); { __m256i vx = _mm256_set1_epi32(w4); a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx, vw0)), ones16)); a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx, vw1)), ones16)); }
                    std::memcpy(&w4, qx[2] + k4, 4); { __m256i vx = _mm256_set1_epi32(w4); a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx, vw0)), ones16)); a12 = _mm256_add_epi32(a12, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx, vw1)), ones16)); }
                    std::memcpy(&w4, qx[3] + k4, 4); { __m256i vx = _mm256_set1_epi32(w4); a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(vx, vw0)), ones16)); a13 = _mm256_add_epi32(a13, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(vx, vw1)), ones16)); }
                }
                const __m256 rd0 = _mm256_loadu_ps(W.row_d.data() + r),     vb0 = bias ? _mm256_loadu_ps(bias + r)     : _mm256_setzero_ps();
                const __m256 rd1 = _mm256_loadu_ps(W.row_d.data() + r + 8), vb1 = bias ? _mm256_loadu_ps(bias + r + 8) : _mm256_setzero_ps();
                auto emit = [&](int c, __m256i lo, __m256i hi) noexcept {
                    _mm256_storeu_ps(yn[c] + r,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), _mm256_mul_ps(rd0, vdx[c]), vb0));
                    _mm256_storeu_ps(yn[c] + r + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_mul_ps(rd1, vdx[c]), vb1));
                };
                emit(0, a00, a10); emit(1, a01, a11); emit(2, a02, a12); emit(3, a03, a13);
            }
        }
        for (; n < N; ++n) {
            matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
        }
        return;
    }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    // Ultra-fast ARM64 NEON SDOT 16-row x 4-col Broadcast-Pack16 GEMM (16 NEON accumulators, ZERO horizontal reductions!)
    if (W.is_q8 && use_vnni && use_row_q8 && !W.pack16_q8.empty() && C <= 1024) {
        alignas(16) int8_t qx[4][1024];
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            float32x4_t vdx[4];
            float * yn[4];
            for (int c = 0; c < 4; ++c) {
                vdx[c] = vdupq_n_f32(quantize_act_row_s8_neon(X + static_cast<size_t>(n + c) * C, C, qx[c]));
                yn[c]  = Y + static_cast<size_t>(n + c) * R;
            }
            for (int r = 0; r + 16 <= R; r += 16) {
                const int8_t * p0 = W.pack16_q8.data() + static_cast<size_t>(r >> 4) * blk_stride;
                int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
                int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
                for (int kb = 0; kb < nk; ++kb) {
                    const size_t off = static_cast<size_t>(kb) << 6;
                    const int8x16_t vw0 = vld1q_s8(p0 + off + 0);
                    const int8x16_t vw1 = vld1q_s8(p0 + off + 16);
                    const int8x16_t vw2 = vld1q_s8(p0 + off + 32);
                    const int8x16_t vw3 = vld1q_s8(p0 + off + 48);
                    const int k4 = kb << 2;
                    int32_t w4;
                    std::memcpy(&w4, qx[0] + k4, 4); { int8x16_t vx = vreinterpretq_s8_s32(vdupq_n_s32(w4)); a00 = vdotq_s32(a00, vw0, vx); a10 = vdotq_s32(a10, vw1, vx); a20 = vdotq_s32(a20, vw2, vx); a30 = vdotq_s32(a30, vw3, vx); }
                    std::memcpy(&w4, qx[1] + k4, 4); { int8x16_t vx = vreinterpretq_s8_s32(vdupq_n_s32(w4)); a01 = vdotq_s32(a01, vw0, vx); a11 = vdotq_s32(a11, vw1, vx); a21 = vdotq_s32(a21, vw2, vx); a31 = vdotq_s32(a31, vw3, vx); }
                    std::memcpy(&w4, qx[2] + k4, 4); { int8x16_t vx = vreinterpretq_s8_s32(vdupq_n_s32(w4)); a02 = vdotq_s32(a02, vw0, vx); a12 = vdotq_s32(a12, vw1, vx); a22 = vdotq_s32(a22, vw2, vx); a32 = vdotq_s32(a32, vw3, vx); }
                    std::memcpy(&w4, qx[3] + k4, 4); { int8x16_t vx = vreinterpretq_s8_s32(vdupq_n_s32(w4)); a03 = vdotq_s32(a03, vw0, vx); a13 = vdotq_s32(a13, vw1, vx); a23 = vdotq_s32(a23, vw2, vx); a33 = vdotq_s32(a33, vw3, vx); }
                }
                const float32x4_t rd0 = vld1q_f32(W.row_d.data() + r),      vb0 = bias ? vld1q_f32(bias + r)      : vdupq_n_f32(0.0f);
                const float32x4_t rd1 = vld1q_f32(W.row_d.data() + r + 4),  vb1 = bias ? vld1q_f32(bias + r + 4)  : vdupq_n_f32(0.0f);
                const float32x4_t rd2 = vld1q_f32(W.row_d.data() + r + 8),  vb2 = bias ? vld1q_f32(bias + r + 8)  : vdupq_n_f32(0.0f);
                const float32x4_t rd3 = vld1q_f32(W.row_d.data() + r + 12), vb3 = bias ? vld1q_f32(bias + r + 12) : vdupq_n_f32(0.0f);
                auto emit = [&](int c, int32x4_t v0, int32x4_t v1, int32x4_t v2, int32x4_t v3) noexcept {
                    vst1q_f32(yn[c] + r,      vfmaq_f32(vb0, vcvtq_f32_s32(v0), vmulq_f32(rd0, vdx[c])));
                    vst1q_f32(yn[c] + r + 4,  vfmaq_f32(vb1, vcvtq_f32_s32(v1), vmulq_f32(rd1, vdx[c])));
                    vst1q_f32(yn[c] + r + 8,  vfmaq_f32(vb2, vcvtq_f32_s32(v2), vmulq_f32(rd2, vdx[c])));
                    vst1q_f32(yn[c] + r + 12, vfmaq_f32(vb3, vcvtq_f32_s32(v3), vmulq_f32(rd3, vdx[c])));
                };
                emit(0, a00, a10, a20, a30); emit(1, a01, a11, a21, a31);
                emit(2, a02, a12, a22, a32); emit(3, a03, a13, a23, a33);
            }
        }
        for (; n < N; ++n) {
            matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
        }
        return;
    }
#endif
    for (int n = 0; n < N; ++n) {
        matvec_add(W, X + static_cast<size_t>(n) * C, bias, Y + static_cast<size_t>(n) * R, use_vnni, use_row_q8);
    }
}

struct GroupedLinearWeights {
    int groups = 0;
    int out_g  = 0;
    int in_g   = 0;
    std::vector<Matrix> gw; // [groups], each [out_g, in_g]
    std::vector<float>  b;  // [groups * out_g]
};

void grouped_linear(
    const GroupedLinearWeights & gl,
    const float *                x,
    float *                      y,
    bool                         apply_relu,
    bool                         apply_tanh,
    bool                         use_vnni,
    bool                         use_row_q8 = true) noexcept {
    for (int g = 0; g < gl.groups; ++g) {
        const float * bg = gl.b.empty() ? nullptr : (gl.b.data() + static_cast<size_t>(g) * gl.out_g);
        float *       yg = y + static_cast<size_t>(g) * gl.out_g;
        matvec_add(gl.gw[g], x + static_cast<size_t>(g) * gl.in_g, bg, yg, use_vnni, use_row_q8);
        if (apply_relu) {
            int i = 0;
#if defined(__AVX512F__)
            const __m512 z = _mm512_setzero_ps();
            for (; i + 16 <= gl.out_g; i += 16) _mm512_storeu_ps(yg + i, _mm512_max_ps(_mm512_loadu_ps(yg + i), z));
#endif
            for (; i < gl.out_g; ++i) yg[i] = relu_f(yg[i]);
        } else if (apply_tanh) {
            int i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= gl.out_g; i += 16) _mm512_storeu_ps(yg + i, fast_tanh_avx512(_mm512_loadu_ps(yg + i)));
#elif defined(__AVX2__)
            for (; i + 8 <= gl.out_g; i += 8) _mm256_storeu_ps(yg + i, fast_tanh_avx2(_mm256_loadu_ps(yg + i)));
#endif
            for (; i < gl.out_g; ++i) yg[i] = std::tanh(yg[i]);
        }
    }
}

struct GruWeights {
    int    hidden = 0;
    int    input  = 0;
    Matrix w_ih;      // [3*H, I] in [z, r, n] order
    Matrix w_hh;      // [3*H, H] in [z, r, n] order
    std::vector<float> bias;    // [4*H]: bz(b_iz+b_hz), br(b_ir+b_hr), bin, bhn
    std::vector<float> bias_hh; // [3*H]: 0, 0, bhn (for free GEMM epilogue bias folding)
};

// Apply one GRU step given precomputed ih_gates[3*H] = W_ih * x and hidden state h[H] (updated in place).
inline void gru_step_from_ih(
    const GruWeights & gw,
    const float *      ih,       // [3*H]
    float *            h,        // [H] in/out
    float *            hh_buf,   // scratch [3*H]
    bool               use_vnni,
    bool               use_row_q8 = true) noexcept {
    const int H = gw.hidden;
    matvec_add(gw.w_hh, h, nullptr, hh_buf, use_vnni, use_row_q8);
    gru_gates_update(ih, hh_buf, gw.bias.data(), h, H);
}

inline void gru_step(
    const GruWeights & gw,
    const float *      x,
    float *            h,
    float *            ih_buf,
    float *            hh_buf,
    bool               use_vnni,
    bool               use_row_q8 = true) noexcept {
    matvec_add(gw.w_ih, x, nullptr, ih_buf, use_vnni, use_row_q8);
    gru_step_from_ih(gw, ih_buf, h, hh_buf, use_vnni, use_row_q8);
}

struct LayerNormWeights {
    std::vector<float> w;
    std::vector<float> b;
};

inline void layernorm_64_add_inplace(const float * y_in, float * x_inout, const LayerNormWeights & ln) noexcept {
#if defined(__AVX512F__)
    const __m512 v0 = _mm512_loadu_ps(y_in);
    const __m512 v1 = _mm512_loadu_ps(y_in + 16);
    const __m512 v2 = _mm512_loadu_ps(y_in + 32);
    const __m512 v3 = _mm512_loadu_ps(y_in + 48);
    const float mean = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3))) * (1.0f / 64.0f);
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 d0 = _mm512_sub_ps(v0, vm), d1 = _mm512_sub_ps(v1, vm);
    const __m512 d2 = _mm512_sub_ps(v2, vm), d3 = _mm512_sub_ps(v3, vm);
    const __m512 sq = _mm512_fmadd_ps(d0, d0, _mm512_fmadd_ps(d1, d1, _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3))));
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sq) * (1.0f / 64.0f) + 1e-5f));
    const float * lw = ln.w.data();
    const float * lb = ln.b.data();
    _mm512_storeu_ps(x_inout,      _mm512_add_ps(_mm512_loadu_ps(x_inout),      _mm512_fmadd_ps(_mm512_mul_ps(d0, inv), _mm512_loadu_ps(lw),      _mm512_loadu_ps(lb))));
    _mm512_storeu_ps(x_inout + 16, _mm512_add_ps(_mm512_loadu_ps(x_inout + 16), _mm512_fmadd_ps(_mm512_mul_ps(d1, inv), _mm512_loadu_ps(lw + 16), _mm512_loadu_ps(lb + 16))));
    _mm512_storeu_ps(x_inout + 32, _mm512_add_ps(_mm512_loadu_ps(x_inout + 32), _mm512_fmadd_ps(_mm512_mul_ps(d2, inv), _mm512_loadu_ps(lw + 32), _mm512_loadu_ps(lb + 32))));
    _mm512_storeu_ps(x_inout + 48, _mm512_add_ps(_mm512_loadu_ps(x_inout + 48), _mm512_fmadd_ps(_mm512_mul_ps(d3, inv), _mm512_loadu_ps(lw + 48), _mm512_loadu_ps(lb + 48))));
#else
    constexpr int C = 64;
    float sum = 0.0f;
    for (int i = 0; i < C; ++i) sum += y_in[i];
    const float mean = sum * (1.0f / 64.0f);
    float var = 0.0f;
    for (int i = 0; i < C; ++i) {
        const float d = y_in[i] - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt(var * (1.0f / 64.0f) + 1e-5f);
    for (int i = 0; i < C; ++i) {
        x_inout[i] += (y_in[i] - mean) * inv_std * ln.w[i] + ln.b[i];
    }
#endif
}

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
// Fused LayerNorm(64) + residual add + in-register u8 quantization for next GEMM!
inline float layernorm_64_add_quant_avx512(
    const float *            y_in,
    float *                  x_inout,
    const LayerNormWeights & ln,
    uint32_t *               ux_dst) noexcept {
    const __m512 v0 = _mm512_loadu_ps(y_in);
    const __m512 v1 = _mm512_loadu_ps(y_in + 16);
    const __m512 v2 = _mm512_loadu_ps(y_in + 32);
    const __m512 v3 = _mm512_loadu_ps(y_in + 48);
    const float mean = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3))) * (1.0f / 64.0f);
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 d0 = _mm512_sub_ps(v0, vm), d1 = _mm512_sub_ps(v1, vm);
    const __m512 d2 = _mm512_sub_ps(v2, vm), d3 = _mm512_sub_ps(v3, vm);
    const __m512 sq = _mm512_fmadd_ps(d0, d0, _mm512_fmadd_ps(d1, d1, _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3))));
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sq) * (1.0f / 64.0f) + 1e-5f));
    const float * lw = ln.w.data();
    const float * lb = ln.b.data();
    const __m512 o0 = _mm512_add_ps(_mm512_loadu_ps(x_inout),      _mm512_fmadd_ps(_mm512_mul_ps(d0, inv), _mm512_loadu_ps(lw),      _mm512_loadu_ps(lb)));
    const __m512 o1 = _mm512_add_ps(_mm512_loadu_ps(x_inout + 16), _mm512_fmadd_ps(_mm512_mul_ps(d1, inv), _mm512_loadu_ps(lw + 16), _mm512_loadu_ps(lb + 16)));
    const __m512 o2 = _mm512_add_ps(_mm512_loadu_ps(x_inout + 32), _mm512_fmadd_ps(_mm512_mul_ps(d2, inv), _mm512_loadu_ps(lw + 32), _mm512_loadu_ps(lb + 32)));
    const __m512 o3 = _mm512_add_ps(_mm512_loadu_ps(x_inout + 48), _mm512_fmadd_ps(_mm512_mul_ps(d3, inv), _mm512_loadu_ps(lw + 48), _mm512_loadu_ps(lb + 48)));
    _mm512_storeu_ps(x_inout,      o0);
    _mm512_storeu_ps(x_inout + 16, o1);
    _mm512_storeu_ps(x_inout + 32, o2);
    _mm512_storeu_ps(x_inout + 48, o3);
    return ux_dst ? quantize_4zmm_u8_avx512(o0, o1, o2, o3, ux_dst) : 0.0f;
}

// Fused LayerNorm(64) + residual add writing to separate dst (fuses final [F,T] -> [T,F] transpose!).
inline void layernorm_64_add_out_avx512(
    const float *            y_in,
    const float *            x_in,
    float *                  dst_out,
    const LayerNormWeights & ln) noexcept {
    const __m512 v0 = _mm512_loadu_ps(y_in);
    const __m512 v1 = _mm512_loadu_ps(y_in + 16);
    const __m512 v2 = _mm512_loadu_ps(y_in + 32);
    const __m512 v3 = _mm512_loadu_ps(y_in + 48);
    const float mean = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3))) * (1.0f / 64.0f);
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 d0 = _mm512_sub_ps(v0, vm), d1 = _mm512_sub_ps(v1, vm);
    const __m512 d2 = _mm512_sub_ps(v2, vm), d3 = _mm512_sub_ps(v3, vm);
    const __m512 sq = _mm512_fmadd_ps(d0, d0, _mm512_fmadd_ps(d1, d1, _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3))));
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sq) * (1.0f / 64.0f) + 1e-5f));
    const float * lw = ln.w.data();
    const float * lb = ln.b.data();
    _mm512_storeu_ps(dst_out,      _mm512_add_ps(_mm512_loadu_ps(x_in),      _mm512_fmadd_ps(_mm512_mul_ps(d0, inv), _mm512_loadu_ps(lw),      _mm512_loadu_ps(lb))));
    _mm512_storeu_ps(dst_out + 16, _mm512_add_ps(_mm512_loadu_ps(x_in + 16), _mm512_fmadd_ps(_mm512_mul_ps(d1, inv), _mm512_loadu_ps(lw + 16), _mm512_loadu_ps(lb + 16))));
    _mm512_storeu_ps(dst_out + 32, _mm512_add_ps(_mm512_loadu_ps(x_in + 32), _mm512_fmadd_ps(_mm512_mul_ps(d2, inv), _mm512_loadu_ps(lw + 32), _mm512_loadu_ps(lb + 32))));
    _mm512_storeu_ps(dst_out + 48, _mm512_add_ps(_mm512_loadu_ps(x_in + 48), _mm512_fmadd_ps(_mm512_mul_ps(d3, inv), _mm512_loadu_ps(lw + 48), _mm512_loadu_ps(lb + 48))));
}
#endif

struct DprnnBlockWeights {
    GruWeights       intra_fwd;
    GruWeights       intra_bwd;
    Matrix           fc_intra_w;     // [64, 128]
    Matrix           fc_intra_w_fwd; // [64, 64] exact split col [0..63] for zero-cat OPT2/OPT3
    Matrix           fc_intra_w_bwd; // [64, 64] exact split col [64..127] for zero-cat OPT2/OPT3
    std::vector<float> fc_intra_b;
    LayerNormWeights ln_intra;

    GruWeights       inter;
    Matrix           fc_inter_w; // [64, 64]
    std::vector<float> fc_inter_b;
    LayerNormWeights ln_inter;
};

struct SepConv1x3Weights {
    int stride = 1;
    std::vector<float> dw;   // [64, 3]
    std::vector<float> pw;   // [64, 64]
    std::vector<float> pb;   // [64]
    // Transposed SIMD layouts prepared once at load():
    std::vector<float> dw_t; // [3, 64]
    std::vector<float> pw_t; // [64, 64] (pw_t[ic*64 + oc] = pw[oc*64 + ic])

    void prepare_simd() {
        dw_t.resize(3 * 64);
        for (int c = 0; c < 64; ++c) {
            dw_t[0 * 64 + c] = dw[c * 3 + 0];
            dw_t[1 * 64 + c] = dw[c * 3 + 1];
            dw_t[2 * 64 + c] = dw[c * 3 + 2];
        }
        pw_t.resize(64 * 64);
        for (int oc = 0; oc < 64; ++oc) {
            for (int ic = 0; ic < 64; ++ic) {
                pw_t[ic * 64 + oc] = pw[oc * 64 + ic];
            }
        }
    }
};

struct SubPixelConv1x3Weights {
    int fstride = 1;
    std::vector<float> dw;   // [fstride, 64, 3]
    std::vector<float> pw;   // [64, 64]
    std::vector<float> pb;   // [64]
    std::vector<float> dw_t; // [fstride, 3, 64]
    std::vector<float> pw_t; // [64, 64]

    void prepare_simd() {
        dw_t.resize(static_cast<size_t>(fstride) * 3 * 64);
        for (int s = 0; s < fstride; ++s) {
            for (int c = 0; c < 64; ++c) {
                dw_t[(static_cast<size_t>(s) * 3 + 0) * 64 + c] = dw[(static_cast<size_t>(s) * 64 + c) * 3 + 0];
                dw_t[(static_cast<size_t>(s) * 3 + 1) * 64 + c] = dw[(static_cast<size_t>(s) * 64 + c) * 3 + 1];
                dw_t[(static_cast<size_t>(s) * 3 + 2) * 64 + c] = dw[(static_cast<size_t>(s) * 64 + c) * 3 + 2];
            }
        }
        pw_t.resize(64 * 64);
        for (int oc = 0; oc < 64; ++oc) {
            for (int ic = 0; ic < 64; ++ic) {
                pw_t[ic * 64 + oc] = pw[oc * 64 + ic];
            }
        }
    }
};

// 4-bin batched outer-product 64x64 pointwise conv + bias + ReLU (ZERO horizontal reductions!):
// in[N, 64] * pw_t[64, 64] + pb[64] -> ReLU -> out[N, 64].
inline void pw_64x64_relu_batch(
    const float * in,
    int           N,
    const float * pw_t,
    const float * pb,
    float *       out) noexcept {
    constexpr int C = 64;
    int f = 0;
#if defined(__AVX512F__)
    const __m512 b0 = _mm512_loadu_ps(pb);
    const __m512 b1 = _mm512_loadu_ps(pb + 16);
    const __m512 b2 = _mm512_loadu_ps(pb + 32);
    const __m512 b3 = _mm512_loadu_ps(pb + 48);
    const __m512 zero = _mm512_setzero_ps();

    for (; f + 4 <= N; f += 4) {
        const float * x0 = in + static_cast<size_t>(f) * C;
        const float * x1 = x0 + C;
        const float * x2 = x1 + C;
        const float * x3 = x2 + C;

        __m512 a00 = b0, a01 = b1, a02 = b2, a03 = b3;
        __m512 a10 = b0, a11 = b1, a12 = b2, a13 = b3;
        __m512 a20 = b0, a21 = b1, a22 = b2, a23 = b3;
        __m512 a30 = b0, a31 = b1, a32 = b2, a33 = b3;

        for (int ic = 0; ic < C; ++ic) {
            const float * wr = pw_t + static_cast<size_t>(ic) * C;
            const __m512 w0 = _mm512_loadu_ps(wr);
            const __m512 w1 = _mm512_loadu_ps(wr + 16);
            const __m512 w2 = _mm512_loadu_ps(wr + 32);
            const __m512 w3 = _mm512_loadu_ps(wr + 48);

            const __m512 v0 = _mm512_set1_ps(x0[ic]);
            a00 = _mm512_fmadd_ps(v0, w0, a00); a01 = _mm512_fmadd_ps(v0, w1, a01);
            a02 = _mm512_fmadd_ps(v0, w2, a02); a03 = _mm512_fmadd_ps(v0, w3, a03);

            const __m512 v1 = _mm512_set1_ps(x1[ic]);
            a10 = _mm512_fmadd_ps(v1, w0, a10); a11 = _mm512_fmadd_ps(v1, w1, a11);
            a12 = _mm512_fmadd_ps(v1, w2, a12); a13 = _mm512_fmadd_ps(v1, w3, a13);

            const __m512 v2 = _mm512_set1_ps(x2[ic]);
            a20 = _mm512_fmadd_ps(v2, w0, a20); a21 = _mm512_fmadd_ps(v2, w1, a21);
            a22 = _mm512_fmadd_ps(v2, w2, a22); a23 = _mm512_fmadd_ps(v2, w3, a23);

            const __m512 v3 = _mm512_set1_ps(x3[ic]);
            a30 = _mm512_fmadd_ps(v3, w0, a30); a31 = _mm512_fmadd_ps(v3, w1, a31);
            a32 = _mm512_fmadd_ps(v3, w2, a32); a33 = _mm512_fmadd_ps(v3, w3, a33);
        }

        float * o0 = out + static_cast<size_t>(f) * C;
        float * o1 = o0 + C;
        float * o2 = o1 + C;
        float * o3 = o2 + C;
        _mm512_storeu_ps(o0,      _mm512_max_ps(a00, zero)); _mm512_storeu_ps(o0 + 16, _mm512_max_ps(a01, zero));
        _mm512_storeu_ps(o0 + 32, _mm512_max_ps(a02, zero)); _mm512_storeu_ps(o0 + 48, _mm512_max_ps(a03, zero));
        _mm512_storeu_ps(o1,      _mm512_max_ps(a10, zero)); _mm512_storeu_ps(o1 + 16, _mm512_max_ps(a11, zero));
        _mm512_storeu_ps(o1 + 32, _mm512_max_ps(a12, zero)); _mm512_storeu_ps(o1 + 48, _mm512_max_ps(a13, zero));
        _mm512_storeu_ps(o2,      _mm512_max_ps(a20, zero)); _mm512_storeu_ps(o2 + 16, _mm512_max_ps(a21, zero));
        _mm512_storeu_ps(o2 + 32, _mm512_max_ps(a22, zero)); _mm512_storeu_ps(o2 + 48, _mm512_max_ps(a23, zero));
        _mm512_storeu_ps(o3,      _mm512_max_ps(a30, zero)); _mm512_storeu_ps(o3 + 16, _mm512_max_ps(a31, zero));
        _mm512_storeu_ps(o3 + 32, _mm512_max_ps(a32, zero)); _mm512_storeu_ps(o3 + 48, _mm512_max_ps(a33, zero));
    }
    for (; f < N; ++f) {
        const float * xf = in + static_cast<size_t>(f) * C;
        __m512 a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        for (int ic = 0; ic < C; ++ic) {
            const float * wr = pw_t + static_cast<size_t>(ic) * C;
            const __m512 v = _mm512_set1_ps(xf[ic]);
            a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(wr),      a0);
            a1 = _mm512_fmadd_ps(v, _mm512_loadu_ps(wr + 16), a1);
            a2 = _mm512_fmadd_ps(v, _mm512_loadu_ps(wr + 32), a2);
            a3 = _mm512_fmadd_ps(v, _mm512_loadu_ps(wr + 48), a3);
        }
        float * of = out + static_cast<size_t>(f) * C;
        _mm512_storeu_ps(of,      _mm512_max_ps(a0, zero));
        _mm512_storeu_ps(of + 16, _mm512_max_ps(a1, zero));
        _mm512_storeu_ps(of + 32, _mm512_max_ps(a2, zero));
        _mm512_storeu_ps(of + 48, _mm512_max_ps(a3, zero));
    }
#elif defined(__AVX2__)
    const __m256 zero = _mm256_setzero_ps();
    for (; f < N; ++f) {
        const float * xf = in + static_cast<size_t>(f) * C;
        __m256 a[8];
        for (int k = 0; k < 8; ++k) a[k] = _mm256_loadu_ps(pb + k * 8);
        for (int ic = 0; ic < C; ++ic) {
            const float * wr = pw_t + static_cast<size_t>(ic) * C;
            const __m256 v = _mm256_set1_ps(xf[ic]);
            for (int k = 0; k < 8; ++k) a[k] = _mm256_fmadd_ps(v, _mm256_loadu_ps(wr + k * 8), a[k]);
        }
        float * of = out + static_cast<size_t>(f) * C;
        for (int k = 0; k < 8; ++k) _mm256_storeu_ps(of + k * 8, _mm256_max_ps(a[k], zero));
    }
#else
    for (; f < N; ++f) {
        const float * xf = in + static_cast<size_t>(f) * C;
        float * of = out + static_cast<size_t>(f) * C;
        std::memcpy(of, pb, C * sizeof(float));
        for (int ic = 0; ic < C; ++ic) {
            const float xv = xf[ic];
            const float * wr = pw_t + static_cast<size_t>(ic) * C;
            for (int oc = 0; oc < C; ++oc) of[oc] += xv * wr[oc];
        }
        for (int oc = 0; oc < C; ++oc) of[oc] = relu_f(of[oc]);
    }
#endif
}

inline void dw_1x3_64(
    const float * x_m1,
    const float * x_0,
    const float * x_p1,
    const float * dw_t, // [3, 64]
    float *       dst) noexcept {
    const float * w0 = dw_t;
    const float * w1 = dw_t + 64;
    const float * w2 = dw_t + 128;
#if defined(__AVX512F__)
    for (int k = 0; k < 64; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x_0 + k), _mm512_loadu_ps(w1 + k));
        if (x_m1) v = _mm512_fmadd_ps(_mm512_loadu_ps(x_m1 + k), _mm512_loadu_ps(w0 + k), v);
        if (x_p1) v = _mm512_fmadd_ps(_mm512_loadu_ps(x_p1 + k), _mm512_loadu_ps(w2 + k), v);
        _mm512_storeu_ps(dst + k, v);
    }
#elif defined(__AVX2__)
    for (int k = 0; k < 64; k += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x_0 + k), _mm256_loadu_ps(w1 + k));
        if (x_m1) v = _mm256_fmadd_ps(_mm256_loadu_ps(x_m1 + k), _mm256_loadu_ps(w0 + k), v);
        if (x_p1) v = _mm256_fmadd_ps(_mm256_loadu_ps(x_p1 + k), _mm256_loadu_ps(w2 + k), v);
        _mm256_storeu_ps(dst + k, v);
    }
#else
    for (int c = 0; c < 64; ++c) {
        float v = w1[c] * x_0[c];
        if (x_m1) v += w0[c] * x_m1[c];
        if (x_p1) v += w2[c] * x_p1[c];
        dst[c] = v;
    }
#endif
}

// Depthwise 1x3 (pad=1, stride=s) + Pointwise 64x64 + bias + ReLU on channels-last [F_in, 64] -> [F_out, 64].
void sep_conv_1x3_relu(
    const SepConv1x3Weights & c,
    const float *             in,     // [F_in, 64]
    int                       f_in,
    float *                   out,    // [F_out, 64]
    int                       f_out,
    float *                   dw_buf  // [f_out * 64]
) noexcept {
    constexpr int C = 64;
    for (int fo = 0; fo < f_out; ++fo) {
        const int fi = fo * c.stride;
        const float * x_m1 = (fi > 0)        ? (in + static_cast<size_t>(fi - 1) * C) : nullptr;
        const float * x_0  =                   (in + static_cast<size_t>(fi)     * C);
        const float * x_p1 = (fi + 1 < f_in) ? (in + static_cast<size_t>(fi + 1) * C) : nullptr;
        dw_1x3_64(x_m1, x_0, x_p1, c.dw_t.data(), dw_buf + static_cast<size_t>(fo) * C);
    }
    pw_64x64_relu_batch(dw_buf, f_out, c.pw_t.data(), c.pb.data(), out);
}

// SubPixel upsample depthwise 1x3 (pad=1, S sub-convs) + Pointwise 64x64 + bias + ReLU:
// [F_in, 64] -> [F_in * fstride, 64].
void subpixel_conv_1x3_relu(
    const SubPixelConv1x3Weights & c,
    const float *                  in,     // [F_in, 64]
    int                            f_in,
    float *                        out,    // [F_in * S, 64]
    float *                        dw_buf  // [F_in * S * 64]
) noexcept {
    constexpr int C = 64;
    const int S = c.fstride;
    for (int fi = 0; fi < f_in; ++fi) {
        const float * x_m1 = (fi > 0)        ? (in + static_cast<size_t>(fi - 1) * C) : nullptr;
        const float * x_0  =                   (in + static_cast<size_t>(fi)     * C);
        const float * x_p1 = (fi + 1 < f_in) ? (in + static_cast<size_t>(fi + 1) * C) : nullptr;
        for (int s = 0; s < S; ++s) {
            dw_1x3_64(x_m1, x_0, x_p1,
                      c.dw_t.data() + static_cast<size_t>(s) * 3 * C,
                      dw_buf + static_cast<size_t>(fi * S + s) * C);
        }
    }
    pw_64x64_relu_batch(dw_buf, f_in * S, c.pw_t.data(), c.pb.data(), out);
}

// Broadcast-FMA 64-channel initial conv (K=9 for erb_conv0, K=18 for df_conv0):
// patch[K] * wt[K, 64] + b[64] -> ReLU -> dst[64].
inline void conv_init_64_relu(const float * patch, int K, const float * wt, const float * b, float * dst) noexcept {
#if defined(__AVX512F__)
    __m512 a0 = _mm512_loadu_ps(b);
    __m512 a1 = _mm512_loadu_ps(b + 16);
    __m512 a2 = _mm512_loadu_ps(b + 32);
    __m512 a3 = _mm512_loadu_ps(b + 48);
    for (int k = 0; k < K; ++k) {
        const __m512 vp = _mm512_set1_ps(patch[k]);
        const float * wr = wt + static_cast<size_t>(k) * 64;
        a0 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(wr),      a0);
        a1 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(wr + 16), a1);
        a2 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(wr + 32), a2);
        a3 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(wr + 48), a3);
    }
    const __m512 zero = _mm512_setzero_ps();
    _mm512_storeu_ps(dst,      _mm512_max_ps(a0, zero));
    _mm512_storeu_ps(dst + 16, _mm512_max_ps(a1, zero));
    _mm512_storeu_ps(dst + 32, _mm512_max_ps(a2, zero));
    _mm512_storeu_ps(dst + 48, _mm512_max_ps(a3, zero));
#elif defined(__AVX2__)
    __m256 a[8];
    for (int i = 0; i < 8; ++i) a[i] = _mm256_loadu_ps(b + i * 8);
    for (int k = 0; k < K; ++k) {
        const __m256 vp = _mm256_set1_ps(patch[k]);
        const float * wr = wt + static_cast<size_t>(k) * 64;
        for (int i = 0; i < 8; ++i) a[i] = _mm256_fmadd_ps(vp, _mm256_loadu_ps(wr + i * 8), a[i]);
    }
    const __m256 zero = _mm256_setzero_ps();
    for (int i = 0; i < 8; ++i) _mm256_storeu_ps(dst + i * 8, _mm256_max_ps(a[i], zero));
#else
    std::memcpy(dst, b, 64 * sizeof(float));
    for (int k = 0; k < K; ++k) {
        const float pv = patch[k];
        const float * wr = wt + static_cast<size_t>(k) * 64;
        for (int c = 0; c < 64; ++c) dst[c] += pv * wr[c];
    }
    for (int c = 0; c < 64; ++c) dst[c] = relu_f(dst[c]);
#endif
}

inline void convp_relu_add_64(const float * src, const float * add, const float * w, const float * b, float * dst, int F) noexcept {
#if defined(__AVX512F__)
    const __m512 w0 = _mm512_loadu_ps(w),      w1 = _mm512_loadu_ps(w + 16), w2 = _mm512_loadu_ps(w + 32), w3 = _mm512_loadu_ps(w + 48);
    const __m512 b0 = _mm512_loadu_ps(b),      b1 = _mm512_loadu_ps(b + 16), b2 = _mm512_loadu_ps(b + 32), b3 = _mm512_loadu_ps(b + 48);
    const __m512 z = _mm512_setzero_ps();
    for (int f = 0; f < F; ++f) {
        const float * s = src + static_cast<size_t>(f) * 64;
        const float * a = add + static_cast<size_t>(f) * 64;
        float *       d = dst + static_cast<size_t>(f) * 64;
        _mm512_storeu_ps(d,      _mm512_add_ps(_mm512_max_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s),      w0, b0), z), _mm512_loadu_ps(a)));
        _mm512_storeu_ps(d + 16, _mm512_add_ps(_mm512_max_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s + 16), w1, b1), z), _mm512_loadu_ps(a + 16)));
        _mm512_storeu_ps(d + 32, _mm512_add_ps(_mm512_max_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s + 32), w2, b2), z), _mm512_loadu_ps(a + 32)));
        _mm512_storeu_ps(d + 48, _mm512_add_ps(_mm512_max_ps(_mm512_fmadd_ps(_mm512_loadu_ps(s + 48), w3, b3), z), _mm512_loadu_ps(a + 48)));
    }
#else
    for (int f = 0; f < F; ++f) {
        const float * s = src + static_cast<size_t>(f) * 64;
        const float * a = add + static_cast<size_t>(f) * 64;
        float *       d = dst + static_cast<size_t>(f) * 64;
        for (int c = 0; c < 64; ++c) d[c] = relu_f(s[c] * w[c] + b[c]) + a[c];
    }
#endif
}

// Vectorized df_convp for one frequency bin f:
// Accumulates 5 taps of 32 floats across 5 output channels per group (2x AVX-512 FMAs/tap, 1 reduction/oc).
inline void df_convp_bin(
    const float * buf,             // [5, nb_df, 64]
    size_t        c0_frame_floats, // nb_df * 64
    int           f,
    const float * w,               // [2, 5, 5, 32]
    const float * pw,              // [10, 10]
    const float * pb,              // [10]
    const float * df_o,            // [10]
    float *       dst_c            // [10]
) noexcept {
    float gtmp[10];
#if defined(__AVX512F__)
    for (int grp = 0; grp < 2; ++grp) {
        const size_t f_off = static_cast<size_t>(f) * 64 + static_cast<size_t>(grp) * 32;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(), a4 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps(), b4 = _mm512_setzero_ps();
        const float * wg = w + static_cast<size_t>(grp) * (5 * 5 * 32);
        for (int kt = 0; kt < 5; ++kt) {
            const float * cf = buf + static_cast<size_t>(kt) * c0_frame_floats + f_off;
            const __m512 x0 = _mm512_loadu_ps(cf);
            const __m512 x1 = _mm512_loadu_ps(cf + 16);
            const size_t koff = static_cast<size_t>(kt) * 32;
            a0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wg + 0 * 160 + koff),      a0);
            b0 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wg + 0 * 160 + koff + 16), b0);
            a1 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wg + 1 * 160 + koff),      a1);
            b1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wg + 1 * 160 + koff + 16), b1);
            a2 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wg + 2 * 160 + koff),      a2);
            b2 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wg + 2 * 160 + koff + 16), b2);
            a3 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wg + 3 * 160 + koff),      a3);
            b3 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wg + 3 * 160 + koff + 16), b3);
            a4 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(wg + 4 * 160 + koff),      a4);
            b4 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(wg + 4 * 160 + koff + 16), b4);
        }
        gtmp[grp * 5 + 0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
        gtmp[grp * 5 + 1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
        gtmp[grp * 5 + 2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
        gtmp[grp * 5 + 3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
        gtmp[grp * 5 + 4] = _mm512_reduce_add_ps(_mm512_add_ps(a4, b4));
    }
#else
    for (int grp = 0; grp < 2; ++grp) {
        const int ch_off = grp * 32;
        for (int oc = 0; oc < 5; ++oc) {
            float acc = 0.0f;
            for (int kt = 0; kt < 5; ++kt) {
                const float * cf = buf + static_cast<size_t>(kt) * c0_frame_floats + static_cast<size_t>(f) * 64 + ch_off;
                const float * wk = w + (static_cast<size_t>(grp * 5 + oc) * 5 + kt) * 32;
                acc += dot_f32(cf, wk, 32);
            }
            gtmp[grp * 5 + oc] = acc;
        }
    }
#endif
    for (int k = 0; k < 10; ++k) {
        const float * pwk = pw + static_cast<size_t>(k) * 10;
        float p = pb[k];
        for (int j = 0; j < 10; ++j) p += pwk[j] * gtmp[j];
        dst_c[k] = df_o[k] + relu_f(p);
    }
}

inline void conv0_out_sigmoid(const float * skip_buf, int f0, const float * wt, float b_out, float * mask_raw) noexcept {
    const float * w0 = wt;
    const float * w1 = wt + 64;
    const float * w2 = wt + 128;
    for (int f = 0; f < f0; ++f) {
        const float * xm1 = (f > 0)      ? (skip_buf + static_cast<size_t>(f - 1) * 64) : nullptr;
        const float * x0  =                (skip_buf + static_cast<size_t>(f)     * 64);
        const float * xp1 = (f + 1 < f0) ? (skip_buf + static_cast<size_t>(f + 1) * 64) : nullptr;
        float acc = b_out;
#if defined(__AVX512F__)
        __m512 s = _mm512_setzero_ps();
        for (int k = 0; k < 64; k += 16) {
            s = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), _mm512_loadu_ps(w1 + k), s);
            if (xm1) s = _mm512_fmadd_ps(_mm512_loadu_ps(xm1 + k), _mm512_loadu_ps(w0 + k), s);
            if (xp1) s = _mm512_fmadd_ps(_mm512_loadu_ps(xp1 + k), _mm512_loadu_ps(w2 + k), s);
        }
        acc += _mm512_reduce_add_ps(s);
#else
        for (int c = 0; c < 64; ++c) {
            acc += w1[c] * x0[c];
            if (xm1) acc += w0[c] * xm1[c];
            if (xp1) acc += w2[c] * xp1[c];
        }
#endif
        mask_raw[f] = sigmoid_f(acc);
    }
}

// Exact polyphase Hann-windowed sinc resampler (zero-dep, SIMD FIR table for rational rates,
// supports any sr_in -> sr_out; >150x faster than scalar sin/cos per sample!).
std::vector<float> resample_sinc(std::span<const float> in, int sr_in, int sr_out) {
    if (in.empty() || sr_in <= 0 || sr_out <= 0) return {};
    if (sr_in == sr_out) return std::vector<float>(in.begin(), in.end());

    const int n_in = static_cast<int>(in.size());
    const int n_out = std::max(1, static_cast<int>(std::llround(static_cast<double>(n_in) * sr_out / sr_in)));
    std::vector<float> out(static_cast<size_t>(n_out), 0.0f);

    const double ratio = static_cast<double>(sr_out) / static_cast<double>(sr_in);
    const double cutoff = std::min(1.0, ratio) * 0.96;
    constexpr int kHalfTaps = 16;
    constexpr int kTaps = 2 * kHalfTaps + 1; // 33 taps
    const double scale = cutoff;

    const int g = std::gcd(sr_in, sr_out);
    const int L = sr_out / g;
    const int M = sr_in / g;

    if (L <= 512) {
        // Precompute exact normalized & raw polyphase tap tables for all L phases (tiny: <= 68 KB)
        std::vector<float> tbl_norm(static_cast<size_t>(L) * kTaps, 0.0f);
        std::vector<float> tbl_raw(static_cast<size_t>(L) * kTaps, 0.0f);
        for (int p = 0; p < L; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(L);
            double wsum = 0.0;
            double tmp[kTaps];
            for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
                const double d = frac - static_cast<double>(k);
                const double ad = std::fabs(d);
                double w = 0.0;
                if (ad < static_cast<double>(kHalfTaps)) {
                    const double x = kPi * d * cutoff;
                    const double sinc = (std::fabs(x) < 1e-9) ? 1.0 : (std::sin(x) / x);
                    const double hann = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalfTaps)));
                    w = sinc * hann * scale;
                }
                tmp[k + kHalfTaps] = w;
                wsum += w;
            }
            const double inv_w = wsum > 1e-12 ? (1.0 / wsum) : 0.0;
            float * wn = tbl_norm.data() + static_cast<size_t>(p) * kTaps;
            float * wr = tbl_raw.data()  + static_cast<size_t>(p) * kTaps;
            for (int t = 0; t < kTaps; ++t) {
                wr[t] = static_cast<float>(tmp[t]);
                wn[t] = static_cast<float>(tmp[t] * inv_w);
            }
        }

        const float * in_ptr = in.data();
        int64_t num = 0;
        for (int i = 0; i < n_out; ++i) {
            const int center = static_cast<int>(num / L);
            const int phase  = static_cast<int>(num % L);
            num += M;
            const int start = center - kHalfTaps;
            if (start >= 0 && start + kTaps <= n_in) {
                out[i] = dot_f32(tbl_norm.data() + static_cast<size_t>(phase) * kTaps, in_ptr + start, kTaps);
            } else {
                const float * wr = tbl_raw.data() + static_cast<size_t>(phase) * kTaps;
                float acc = 0.0f, wsum = 0.0f;
                for (int t = 0; t < kTaps; ++t) {
                    const int idx = start + t;
                    if (idx < 0 || idx >= n_in) continue;
                    const float w = wr[t];
                    acc  += w * in_ptr[idx];
                    wsum += w;
                }
                out[i] = wsum > 1e-12f ? (acc / wsum) : 0.0f;
            }
        }
        return out;
    }

    for (int i = 0; i < n_out; ++i) {
        const double src = static_cast<double>(i) / ratio;
        const int center = static_cast<int>(std::floor(src));
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
            const int idx = center + k;
            if (idx < 0 || idx >= n_in) continue;
            const double d = src - static_cast<double>(idx);
            const double ad = std::fabs(d);
            if (ad >= static_cast<double>(kHalfTaps)) continue;
            const double x = kPi * d * cutoff;
            const double sinc = (std::fabs(x) < 1e-9) ? 1.0 : (std::sin(x) / x);
            const double hann = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalfTaps)));
            const double w = sinc * hann * scale;
            acc += w * static_cast<double>(in[idx]);
            wsum += w;
        }
        out[i] = wsum > 1e-12 ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

} // namespace

// ============================================================================
// Per-stream state (isolated, lightweight ~150-360 KB + reusable scratch)
// ============================================================================
struct DpdfNetModel::State {
    // Persistent causal neural states
    std::vector<float> erb_norm;     // [nb_erb]
    std::vector<float> spec_norm;    // [nb_df]
    std::vector<float> erb_conv0_buf;// [3 * nb_erb]
    std::vector<float> df_conv0_buf; // [3 * 2 * nb_df] (time-major [t][c][f])
    std::vector<float> dprnn_erb_h;  // [dprnn_blocks * F3 * 64]
    std::vector<float> dprnn_df_h;   // [dprnn_blocks * (nb_df/2) * 64]
    std::vector<float> enc_gru_h;    // [256]
    std::vector<float> erb_dec_h0;   // [256]
    std::vector<float> erb_dec_h1;   // [256]
    std::vector<float> df_dec_h0;    // [256]
    std::vector<float> df_dec_h1;    // [256]
    std::vector<float> df_convp_buf; // [5 * nb_df * 64] (time-major [t][f][c])
    std::vector<float> mask_spec_buf;// [3 * freq_bins * 2]
    std::vector<float> df_coefs_buf; // [3 * nb_df * 5 * 2]
    std::vector<float> df_spec_buf;  // [5 * freq_bins * 2]

    // Reusable per-frame / per-chunk scratch buffers (zero heap alloc in hot loop)
    std::vector<float> s_norm;       // [freq_bins * 2]
    std::vector<float> feat_erb;     // [nb_erb]
    std::vector<float> feat_spec;    // [2 * nb_df]
    std::vector<float> e0, e1, e2, e3, e3_dp;
    std::vector<float> c0, c1, c1_dp;
    std::vector<float> u3, u2, u1, skip_buf;
    std::vector<float> mask_raw, mask_full;
    std::vector<float> cemb, e_emb, comb;
    std::vector<float> emb_in, emb;
    std::vector<float> d_in, d_emb, d_e3;
    std::vector<float> df_in, df_h, df_skip_out, df_out_flat, df_coefs;
    std::vector<float> dprnn_ih, dprnn_hh, dprnn_fwd, dprnn_bwd, dprnn_cat, dprnn_fc;
    std::vector<float> dprnn_h_t, dprnn_hh_t;
    std::vector<uint32_t> dprnn_ux_out, dprnn_ux_h, dprnn_ux_fwd, dprnn_ux_bwd;
    std::vector<float>    dprnn_dx_out, dprnn_dx_h, dprnn_dx_fwd, dprnn_dx_bwd;
    std::vector<float> gru_ih_batch; // [max_chunk * 768]
    std::vector<float> gru_hh;       // [768]
    std::vector<float> dw_tmp;       // [max(f0, nb_df) * 64]
    // Pre-allocated chunk scratch buffers (zero heap alloc in hot loop!)
    std::vector<float> s_norm_all;
    std::vector<float> e0_all, e1_all, e2_all, e3_all, e3_dp_all;
    std::vector<float> c0_all, c1_all, c1_dp_all;
    std::vector<float> emb_in_all, emb_all, d_in_all, erb_h0_all, erb_h1_all;
    std::vector<float> df_in_all, df_h0_all, df_h1_all;
    std::vector<float> fft_scr_re, fft_scr_im, fft_full_re, fft_full_im, fft_win_in, fft_out_t;

    // Streaming PCM16 state (for server real-time STT path)
    int                stream_in_sr = 16000;
    std::vector<float> stream_raw_in;    // accumulated input samples for clean finish/blend
    std::vector<float> stream_model_buf; // model-SR unframed tail
    std::vector<float> stream_ola_tail;  // [hop_length] overlap-add carry
    std::vector<float> stream_out_model; // enhanced samples at model SR
    std::vector<float> stream_chunk_f32; // reusable per-push float conversion buffer (zero malloc!)
    std::vector<float> stream_spec_in;   // reusable per-push STFT input buffer (zero malloc!)
    std::vector<float> stream_spec_out;  // reusable per-push STFT output buffer (zero malloc!)
    int                stream_frames_done    = 0;
    size_t             stream_popped_samples = 0;
    bool               stream_started        = false;
    double             stream_infer_ms       = 0.0;

    // Causal per-frame adaptive STFT attenuation-limit state (exact 4-hop lookahead ring)
    bool                   stream_adaptive_enabled = false;
    DpdfNetAdaptiveOptions stream_adaptive_opts;
    std::vector<float>     stream_spec_in_ring; // [4 * freq_bins * 2]
    int                    stream_spec_ring_pos = 0;
    int                    stream_spec_ring_seen = 0;
    float                  stream_adapt_snr_db_ema   = 12.0f;
    bool                   stream_adapt_snr_init     = false;
    double                 stream_adapt_attn_sum_db  = 0.0;
    int                    stream_adapt_active_frames = 0;
    float                  stream_adapt_max_attn_db  = 0.0f;
};

struct DpdfNetModel::Impl {
    bool          loaded = false;
    DpdfNetConfig cfg;
    DpdfNetNaturalOptions default_natural;
    std::string   backend = "CPU";
    bool          use_vnni = true;
    bool          use_row_q8 = true;
    bool          use_opt2 = true;
    bool          use_opt4 = true;
    bool          profile_stages = false;
    int           chunk_frames = 8;

    mutable double prof_feat_ms = 0.0;
    mutable double prof_enc_conv_ms = 0.0;
    mutable double prof_dprnn_ms = 0.0;
    mutable double prof_backbone_ms = 0.0;
    mutable double prof_dec_conv_ms = 0.0;
    mutable double prof_df_convp_ms = 0.0;
    mutable int    prof_frames = 0;

    int f0 = 32;
    int f1 = 16;
    int f2 = 8;
    int f3 = 8;
    int f_df_half = 48;

    MixedRadixFft fft;

    // Filterbanks & initial norm states
    std::vector<float> erb_norm_init;
    std::vector<float> spec_norm_init;
    std::vector<float> erb_fb;     // [freq_bins, 32]
    std::vector<float> erb_inv_fb; // [32, freq_bins]

    // Encoder weights
    std::vector<float> enc_erb0_w;  // [64, 3, 3]
    std::vector<float> enc_erb0_wt; // [9, 64] transposed for SIMD
    std::vector<float> enc_erb0_b;  // [64]
    SepConv1x3Weights  enc_erb[3];
    std::vector<float> enc_df0_w;   // [64, 2, 3, 3] (algebraically fused!)
    std::vector<float> enc_df0_wt;  // [18, 64] transposed for SIMD
    std::vector<float> enc_df0_b;   // [64]
    SepConv1x3Weights  enc_df1;
    std::vector<DprnnBlockWeights> dprnn_erb;
    std::vector<DprnnBlockWeights> dprnn_df;
    GroupedLinearWeights enc_df_fc_emb;
    GroupedLinearWeights enc_erb_fc_emb; // 48 kHz HR only
    GroupedLinearWeights enc_emb_lin_in;
    GruWeights           enc_emb_g0;
    GroupedLinearWeights enc_emb_lin_out;

    // ERB Decoder weights
    GroupedLinearWeights erb_dec_lin_in;
    GruWeights           erb_dec_g0;
    GruWeights           erb_dec_g1;
    GroupedLinearWeights erb_dec_lin_out;
    GroupedLinearWeights erb_dec_erb_fc_emb; // 48 kHz HR only
    std::vector<float>   convp_w[4];         // [0..3], each [64]
    std::vector<float>   convp_b[4];         // [0..3], each [64]
    SubPixelConv1x3Weights convt[3];         // index 0=convt3, 1=convt2, 2=convt1
    std::vector<float>   conv0_out_w;        // [64, 3]
    std::vector<float>   conv0_out_wt;       // [3, 64] transposed for SIMD
    float                conv0_out_b = 0.0f;

    // DF Decoder weights
    GroupedLinearWeights df_dec_lin_in;
    GruWeights           df_dec_g0;
    GruWeights           df_dec_g1;
    GroupedLinearWeights df_dec_skip;
    GroupedLinearWeights df_dec_out;
    std::vector<float>   df_convp_w;  // [2, 5, 5, 32]
    std::vector<float>   df_convp_pw; // [10, 10]
    std::vector<float>   df_convp_pb; // [10]

    void clear() {
        loaded = false;
        dprnn_erb.clear();
        dprnn_df.clear();
    }

    static bool read_matrix_raw(
        gguf_context * ctx,
        std::ifstream & ifs,
        size_t data_offset,
        const std::string & name,
        Matrix & out,
        std::string * err) {
        const int64_t tid = gguf_find_tensor(ctx, name.c_str());
        if (tid < 0) {
            if (err) *err = "Missing DPDFNet GGUF tensor: " + name;
            return false;
        }
        const enum ggml_type ttype = gguf_get_tensor_type(ctx, tid);
        const size_t nbytes = gguf_get_tensor_size(ctx, tid);
        const size_t toff   = gguf_get_tensor_offset(ctx, tid);

        std::vector<uint8_t> raw(nbytes);
        ifs.seekg(static_cast<std::streamoff>(data_offset + toff), std::ios::beg);
        ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(nbytes));
        if (!ifs) {
            if (err) *err = "Failed to read tensor bytes: " + name;
            return false;
        }

        if (ttype == GGML_TYPE_F32) {
            out.is_q8 = false;
            out.f32.resize(nbytes / sizeof(float));
            std::memcpy(out.f32.data(), raw.data(), nbytes);
        } else if (ttype == GGML_TYPE_F16) {
            out.is_q8 = false;
            const size_t n = nbytes / sizeof(uint16_t);
            out.f32.resize(n);
            const auto * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
            for (size_t i = 0; i < n; ++i) out.f32[i] = ggml_fp16_to_fp32(src[i]);
        } else if (ttype == GGML_TYPE_Q8_0) {
            out.is_q8 = true;
            const size_t nblocks = nbytes / 34;
            out.q8.resize(nblocks * 32);
            out.d8.resize(nblocks);
            out.c8.resize(nblocks);
            for (size_t b = 0; b < nblocks; ++b) {
                const uint8_t * blk = raw.data() + b * 34;
                ggml_fp16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = ggml_fp16_to_fp32(d16);
                out.d8[b] = d;
                const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
                int32_t sum_q = 0;
                int8_t * dst = out.q8.data() + b * 32;
                for (int k = 0; k < 32; ++k) {
                    dst[k] = qs[k];
                    sum_q += qs[k];
                }
                out.c8[b] = -128.0f * static_cast<float>(sum_q) * d;
            }
        } else {
            if (err) *err = "Unsupported DPDFNet tensor type for: " + name;
            return false;
        }
        return true;
    }

    static bool read_f32_vec(
        gguf_context * ctx,
        std::ifstream & ifs,
        size_t data_offset,
        const std::string & name,
        std::vector<float> & out,
        std::string * err) {
        Matrix m;
        if (!read_matrix_raw(ctx, ifs, data_offset, name, m, err)) return false;
        if (m.is_q8) {
            if (err) *err = "Expected F32/F16 tensor for: " + name;
            return false;
        }
        out = std::move(m.f32);
        return true;
    }

    static void prepare_row_q8(Matrix & m) {
        if (!m.is_q8 || (m.cols % 64) != 0) return;
        const int R = m.rows;
        const int C = m.cols;
        const int nb = C >> 5;
        const bool do_pack16 = ((R % 16) == 0) && env_flag_enabled("GGML_ARIFI_DPDFNET_PACK16", true);
        if (do_pack16) {
            m.pack16_q8.resize(static_cast<size_t>(R) * C);
            m.row_q8.clear();
        } else {
            m.row_q8.resize(static_cast<size_t>(R) * C);
            m.pack16_q8.clear();
        }
        m.row_d.resize(R);
        m.row_c.resize(R);
        std::vector<float> row_f(static_cast<size_t>(C));
        std::vector<int8_t> row_tmp(static_cast<size_t>(C));
        const int nk = C >> 2;
        const size_t blk_stride = static_cast<size_t>(16) * C;
        for (int r = 0; r < R; ++r) {
            const int8_t * qr = m.q8.data() + static_cast<size_t>(r) * C;
            const float *  dr = m.d8.data() + static_cast<size_t>(r) * nb;
            float amax = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float db = dr[b];
                for (int k = 0; k < 32; ++k) {
                    const float v = static_cast<float>(qr[(b << 5) + k]) * db;
                    row_f[(b << 5) + k] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            }
            const float d = amax * (1.0f / 127.0f);
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            m.row_d[r] = d;
            int32_t sum_q = 0;
            int8_t * dst = do_pack16 ? row_tmp.data() : (m.row_q8.data() + static_cast<size_t>(r) * C);
            for (int c = 0; c < C; ++c) {
                int q = static_cast<int>(std::lrintf(row_f[c] * inv));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst[c] = static_cast<int8_t>(q);
                sum_q += q;
            }
            m.row_c[r] = -128.0f * static_cast<float>(sum_q) * d;
            if (do_pack16) {
                const size_t rb = static_cast<size_t>(r >> 4);
                const size_t lane = static_cast<size_t>(r & 15);
                int8_t * pb = m.pack16_q8.data() + rb * blk_stride;
                for (int kb = 0; kb < nk; ++kb) {
                    int8_t * dst4 = pb + (static_cast<size_t>(kb) << 6) + (lane << 2);
                    dst4[0] = dst[(kb << 2) + 0];
                    dst4[1] = dst[(kb << 2) + 1];
                    dst4[2] = dst[(kb << 2) + 2];
                    dst4[3] = dst[(kb << 2) + 3];
                }
            }
        }
    }

    static bool read_matrix_2d(
        gguf_context * ctx,
        std::ifstream & ifs,
        size_t data_offset,
        const std::string & name,
        int rows,
        int cols,
        Matrix & out,
        std::string * err) {
        out.rows = rows;
        out.cols = cols;
        if (!read_matrix_raw(ctx, ifs, data_offset, name, out, err)) return false;
        const size_t expected = static_cast<size_t>(rows) * cols;
        const size_t got = out.is_q8 ? out.q8.size() : out.f32.size();
        if (got != expected) {
            if (err) *err = "Shape mismatch for " + name;
            return false;
        }
        prepare_row_q8(out);
        return true;
    }

    static bool read_grouped_linear(
        gguf_context * ctx,
        std::ifstream & ifs,
        size_t data_offset,
        const std::string & pfx,
        int groups,
        int out_g,
        int in_g,
        GroupedLinearWeights & gl,
        std::string * err) {
        gl.groups = groups;
        gl.out_g  = out_g;
        gl.in_g   = in_g;
        Matrix big;
        if (!read_matrix_2d(ctx, ifs, data_offset, pfx + ".w", groups * out_g, in_g, big, err)) return false;
        gl.gw.resize(groups);
        const int nb_g = (out_g * in_g) >> 5;
        for (int g = 0; g < groups; ++g) {
            Matrix & gm = gl.gw[g];
            gm.rows  = out_g;
            gm.cols  = in_g;
            gm.is_q8 = big.is_q8;
            if (big.is_q8) {
                gm.q8.assign(big.q8.begin() + static_cast<size_t>(g) * out_g * in_g,
                             big.q8.begin() + static_cast<size_t>(g + 1) * out_g * in_g);
                gm.d8.assign(big.d8.begin() + static_cast<size_t>(g) * nb_g,
                             big.d8.begin() + static_cast<size_t>(g + 1) * nb_g);
                gm.c8.assign(big.c8.begin() + static_cast<size_t>(g) * nb_g,
                             big.c8.begin() + static_cast<size_t>(g + 1) * nb_g);
                prepare_row_q8(gm);
            } else {
                gm.f32.assign(big.f32.begin() + static_cast<size_t>(g) * out_g * in_g,
                              big.f32.begin() + static_cast<size_t>(g + 1) * out_g * in_g);
            }
        }
        if (gguf_find_tensor(ctx, (pfx + ".b").c_str()) >= 0) {
            if (!read_f32_vec(ctx, ifs, data_offset, pfx + ".b", gl.b, err)) return false;
        }
        return true;
    }

    static bool read_gru(
        gguf_context * ctx,
        std::ifstream & ifs,
        size_t data_offset,
        const std::string & pfx,
        int hidden,
        int input,
        GruWeights & gw,
        std::string * err) {
        gw.hidden = hidden;
        gw.input  = input;
        if (!read_matrix_2d(ctx, ifs, data_offset, pfx + ".w_ih", 3 * hidden, input,  gw.w_ih, err)) return false;
        if (!read_matrix_2d(ctx, ifs, data_offset, pfx + ".w_hh", 3 * hidden, hidden, gw.w_hh, err)) return false;
        if (!read_f32_vec(ctx, ifs, data_offset, pfx + ".bias", gw.bias, err)) return false;
        if (static_cast<int>(gw.bias.size()) >= 4 * hidden) {
            gw.bias_hh.assign(static_cast<size_t>(3 * hidden), 0.0f);
            std::memcpy(gw.bias_hh.data() + static_cast<size_t>(2 * hidden),
                        gw.bias.data() + static_cast<size_t>(3 * hidden),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        return true;
    }

    void run_dprnn(
        const std::vector<DprnnBlockWeights> & blocks,
        const float *                          in,       // [F, 64]
        int                                    F,
        float *                                out,      // [F, 64]
        float *                                h_states, // [blocks.size() * F * 64]
        DpdfNetModel::State &                  st) const noexcept {
        constexpr int C = 64;
        std::memcpy(out, in, static_cast<size_t>(F) * C * sizeof(float));
        if (blocks.empty()) return;

        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const auto & blk = blocks[bi];
            float * h_blk = h_states + bi * static_cast<size_t>(F) * C;

            // 1. Intra-chunk bidirectional GRU across frequency bins F (h0 = 0 each frame)
            gemm_nt_add(blk.intra_fwd.w_ih, out, F, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            float h_cur[C] = {};
            for (int f = 0; f < F; ++f) {
                gru_step_from_ih(blk.intra_fwd, st.dprnn_ih.data() + static_cast<size_t>(f) * (3 * C), h_cur, st.dprnn_hh.data(), use_vnni, use_row_q8);
                std::memcpy(st.dprnn_cat.data() + static_cast<size_t>(f) * (2 * C), h_cur, C * sizeof(float));
            }

            gemm_nt_add(blk.intra_bwd.w_ih, out, F, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            std::memset(h_cur, 0, sizeof(h_cur));
            for (int f = F - 1; f >= 0; --f) {
                gru_step_from_ih(blk.intra_bwd, st.dprnn_ih.data() + static_cast<size_t>(f) * (3 * C), h_cur, st.dprnn_hh.data(), use_vnni, use_row_q8);
                std::memcpy(st.dprnn_cat.data() + static_cast<size_t>(f) * (2 * C) + C, h_cur, C * sizeof(float));
            }

            gemm_nt_add(blk.fc_intra_w, st.dprnn_cat.data(), F, blk.fc_intra_b.data(), st.dprnn_fc.data(), use_vnni, use_row_q8);
            for (int f = 0; f < F; ++f) {
                layernorm_64_add_inplace(st.dprnn_fc.data() + static_cast<size_t>(f) * C, out + static_cast<size_t>(f) * C, blk.ln_intra);
            }

            // 2. Inter-chunk unidirectional GRU across time (independent per bin f = 0..F-1!)
            gemm_nt_add(blk.inter.w_ih, out,   F, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            gemm_nt_add(blk.inter.w_hh, h_blk, F, nullptr, st.dprnn_hh.data(), use_vnni, use_row_q8);
            for (int f = 0; f < F; ++f) {
                gru_gates_update(st.dprnn_ih.data() + static_cast<size_t>(f) * (3 * C),
                                 st.dprnn_hh.data() + static_cast<size_t>(f) * (3 * C),
                                 blk.inter.bias.data(),
                                 h_blk + static_cast<size_t>(f) * C,
                                 C);
            }
            gemm_nt_add(blk.fc_inter_w, h_blk, F, blk.fc_inter_b.data(), st.dprnn_fc.data(), use_vnni, use_row_q8);
            for (int f = 0; f < F; ++f) {
                layernorm_64_add_inplace(st.dprnn_fc.data() + static_cast<size_t>(f) * C, out + static_cast<size_t>(f) * C, blk.ln_inter);
            }
        }
    }

    // Chunk-batched DPRNN over T consecutive frames [T, F, 64] -> [T, F, 64].
    // Converts EVERY matrix multiply inside DPRNN — including intra_fwd.w_hh and intra_bwd.w_hh! —
    // into a multi-column 4x4 register-tiled GEMM while keeping 100% bit-exact causal equivalence!
    void run_dprnn_chunk(
        const std::vector<DprnnBlockWeights> & blocks,
        const float *                          in,       // [T, F, 64]
        int                                    T,
        int                                    F,
        float *                                out,      // [T, F, 64]
        float *                                h_states, // [blocks.size() * F * 64]
        DpdfNetModel::State &                  st) const noexcept {
        constexpr int C = 64;
        const int TF = T * F;
        if (blocks.empty()) {
            std::memcpy(out, in, static_cast<size_t>(TF) * C * sizeof(float));
            return;
        }

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        // OPT2 zero-loss fast path: [F, T, 64] contiguous layout (zero 36 KB intra stride misses!)
        // + 48x8 Broadcast-VNNI512 (zero GCC16 spills!) + 2-way ILP Estrin GRU gates + in-register u8 quant!
        const bool can_opt2 = use_opt2 && use_vnni && use_row_q8 &&
                              blocks[0].intra_fwd.w_ih.is_q8 && !blocks[0].intra_fwd.w_ih.pack16_q8.empty();
        if (can_opt2) {
            constexpr int nk64 = C >> 2; // 16 uint32 words per 64-element row
            float *    ft_out = st.dprnn_fwd.data(); // [F, T, 64] cache-contiguous working buffer!
            uint32_t * ux_out = st.dprnn_ux_out.data();
            float *    dx_out = st.dprnn_dx_out.data();
            uint32_t * ux_h   = st.dprnn_ux_h.data();
            float *    dx_h   = st.dprnn_dx_h.data();
            uint32_t * ux_fwd = st.dprnn_ux_fwd.data();
            float *    dx_fwd = st.dprnn_dx_fwd.data();
            uint32_t * ux_bwd = st.dprnn_ux_bwd.data();
            float *    dx_bwd = st.dprnn_dx_bwd.data();

            // Transpose in[T, F, 64] -> ft_out[F, T, 64] AND quantize into ux_out[F, T, 16] in one pass!
            for (int f = 0; f < F; ++f) {
                for (int t = 0; t < T; ++t) {
                    const float * src = in + (static_cast<size_t>(t) * F + static_cast<size_t>(f)) * C;
                    const size_t  ft  = static_cast<size_t>(f) * T + static_cast<size_t>(t);
                    float *       dst = ft_out + ft * C;
                    const __m512 v0 = _mm512_loadu_ps(src),      v1 = _mm512_loadu_ps(src + 16);
                    const __m512 v2 = _mm512_loadu_ps(src + 32), v3 = _mm512_loadu_ps(src + 48);
                    _mm512_storeu_ps(dst,      v0); _mm512_storeu_ps(dst + 16, v1);
                    _mm512_storeu_ps(dst + 32, v2); _mm512_storeu_ps(dst + 48, v3);
                    dx_out[ft] = quantize_4zmm_u8_avx512(v0, v1, v2, v3, ux_out + ft * nk64);
                }
            }

            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                const auto & blk = blocks[bi];
                float * h_blk = h_states + bi * static_cast<size_t>(F) * C;
                const bool split_fc = !blk.fc_intra_w_fwd.pack16_q8.empty() && !blk.fc_intra_w_bwd.pack16_q8.empty();
                const bool opt4 = use_opt4 && split_fc && !blk.intra_fwd.bias_hh.empty() && !blk.intra_bwd.bias_hh.empty() && !blk.inter.bias_hh.empty();

                // 1a. Intra-fwd: 100% CONTIGUOUS [F, T, *]; OPT4 folds bz/br/bin into W_ih & bhn into W_hh epilogues!
                gemm_pack16_prequant_avx512(blk.intra_fwd.w_ih, ux_out, dx_out, TF, opt4 ? blk.intra_fwd.bias.data() : nullptr, st.dprnn_ih.data());
                for (int t = 0; t < T; ++t) {
                    if (opt4) {
                        dx_fwd[t] = gru_gates_init_64_quant_opt4_avx512(
                            st.dprnn_ih.data() + static_cast<size_t>(t) * (3 * C),
                            blk.intra_fwd.bias.data() + 3 * C,
                            st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                            ux_fwd + static_cast<size_t>(t) * nk64);
                    } else if (split_fc) {
                        dx_fwd[t] = gru_gates_init_64_quant_avx512(
                            st.dprnn_ih.data() + static_cast<size_t>(t) * (3 * C),
                            blk.intra_fwd.bias.data(),
                            st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                            nullptr,
                            ux_fwd + static_cast<size_t>(t) * nk64);
                    } else {
                        dx_h[t] = gru_gates_init_64_quant_avx512(
                            st.dprnn_ih.data() + static_cast<size_t>(t) * (3 * C),
                            blk.intra_fwd.bias.data(),
                            st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                            st.dprnn_cat.data() + static_cast<size_t>(t) * (2 * C),
                            (F > 1) ? (ux_h + static_cast<size_t>(t) * nk64) : nullptr);
                    }
                }
                for (int f = 1; f < F; ++f) {
                    const uint32_t * cur_ux = split_fc ? (ux_fwd + static_cast<size_t>(f - 1) * T * nk64) : ux_h;
                    const float *    cur_dx = split_fc ? (dx_fwd + static_cast<size_t>(f - 1) * T)        : dx_h;
                    gemm_pack16_prequant_avx512(blk.intra_fwd.w_hh, cur_ux, cur_dx, T, opt4 ? blk.intra_fwd.bias_hh.data() : nullptr, st.dprnn_hh_t.data());
                    const bool need_q = split_fc || (f + 1 < F);
                    const size_t base_ft = static_cast<size_t>(f) * T;
                    for (int t = 0; t < T; ++t) {
                        const size_t ft = base_ft + static_cast<size_t>(t);
                        if (opt4) {
                            dx_fwd[ft] = gru_gates_update_64_quant_opt4_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                ux_fwd + ft * nk64);
                        } else if (split_fc) {
                            dx_fwd[ft] = gru_gates_update_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                blk.intra_fwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                nullptr,
                                ux_fwd + ft * nk64);
                        } else {
                            dx_h[t] = gru_gates_update_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                blk.intra_fwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                st.dprnn_cat.data() + ft * (2 * C),
                                need_q ? (ux_h + static_cast<size_t>(t) * nk64) : nullptr);
                        }
                    }
                }

                // 1b. Intra-bwd: reuses exact ux_out; OPT4 folds bz/br/bin into W_ih & bhn into W_hh epilogues!
                gemm_pack16_prequant_avx512(blk.intra_bwd.w_ih, ux_out, dx_out, TF, opt4 ? blk.intra_bwd.bias.data() : nullptr, st.dprnn_ih.data());
                {
                    const size_t base_ft = static_cast<size_t>(F - 1) * T;
                    for (int t = 0; t < T; ++t) {
                        const size_t ft = base_ft + static_cast<size_t>(t);
                        if (opt4) {
                            dx_bwd[ft] = gru_gates_init_64_quant_opt4_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                blk.intra_bwd.bias.data() + 3 * C,
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                ux_bwd + ft * nk64);
                        } else if (split_fc) {
                            dx_bwd[ft] = gru_gates_init_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                blk.intra_bwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                nullptr,
                                ux_bwd + ft * nk64);
                        } else {
                            dx_h[t] = gru_gates_init_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                blk.intra_bwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                st.dprnn_cat.data() + ft * (2 * C) + C,
                                (F > 1) ? (ux_h + static_cast<size_t>(t) * nk64) : nullptr);
                        }
                    }
                }
                for (int f = F - 2; f >= 0; --f) {
                    const uint32_t * cur_ux = split_fc ? (ux_bwd + static_cast<size_t>(f + 1) * T * nk64) : ux_h;
                    const float *    cur_dx = split_fc ? (dx_bwd + static_cast<size_t>(f + 1) * T)        : dx_h;
                    gemm_pack16_prequant_avx512(blk.intra_bwd.w_hh, cur_ux, cur_dx, T, opt4 ? blk.intra_bwd.bias_hh.data() : nullptr, st.dprnn_hh_t.data());
                    const bool need_q = split_fc || (f > 0);
                    const size_t base_ft = static_cast<size_t>(f) * T;
                    for (int t = 0; t < T; ++t) {
                        const size_t ft = base_ft + static_cast<size_t>(t);
                        if (opt4) {
                            dx_bwd[ft] = gru_gates_update_64_quant_opt4_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                ux_bwd + ft * nk64);
                        } else if (split_fc) {
                            dx_bwd[ft] = gru_gates_update_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                blk.intra_bwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                nullptr,
                                ux_bwd + ft * nk64);
                        } else {
                            dx_h[t] = gru_gates_update_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                blk.intra_bwd.bias.data(),
                                st.dprnn_h_t.data() + static_cast<size_t>(t) * C,
                                st.dprnn_cat.data() + ft * (2 * C) + C,
                                need_q ? (ux_h + static_cast<size_t>(t) * nk64) : nullptr);
                        }
                    }
                }

                // 1c. fc_intra + LayerNorm + residual + in-register quant of ft_out for inter.w_ih
                if (split_fc) {
                    gemm_pack16_32x8_dual_avx512(
                        blk.fc_intra_w_fwd, ux_fwd, dx_fwd,
                        blk.fc_intra_w_bwd, ux_bwd, dx_bwd,
                        TF, blk.fc_intra_b.data(), st.dprnn_fc.data());
                } else {
                    gemm_nt_add(blk.fc_intra_w, st.dprnn_cat.data(), TF, blk.fc_intra_b.data(), st.dprnn_fc.data(), use_vnni, use_row_q8);
                }
                for (int i = 0; i < TF; ++i) {
                    dx_out[i] = layernorm_64_add_quant_avx512(
                        st.dprnn_fc.data() + static_cast<size_t>(i) * C,
                        ft_out + static_cast<size_t>(i) * C,
                        blk.ln_intra,
                        ux_out + static_cast<size_t>(i) * nk64);
                }

                // 2. Inter-chunk GRU: W_ih uses pre-quantized ux_out[F, T]; W_hh chains directly from ux_fwd[T, F]!
                gemm_pack16_prequant_avx512(blk.inter.w_ih, ux_out, dx_out, TF, opt4 ? blk.inter.bias.data() : nullptr, st.dprnn_ih.data());
                for (int f = 0; f < F; ++f) {
                    const float * hr = h_blk + static_cast<size_t>(f) * C;
                    dx_h[f] = quantize_4zmm_u8_avx512(
                        _mm512_loadu_ps(hr), _mm512_loadu_ps(hr + 16),
                        _mm512_loadu_ps(hr + 32), _mm512_loadu_ps(hr + 48),
                        ux_h + static_cast<size_t>(f) * nk64);
                }
                for (int t = 0; t < T; ++t) {
                    const uint32_t * cur_ux = (t == 0) ? ux_h : (ux_fwd + static_cast<size_t>(t - 1) * F * nk64);
                    const float *    cur_dx = (t == 0) ? dx_h : (dx_fwd + static_cast<size_t>(t - 1) * F);
                    gemm_pack16_prequant_avx512(blk.inter.w_hh, cur_ux, cur_dx, F, opt4 ? blk.inter.bias_hh.data() : nullptr, st.dprnn_hh.data());
                    for (int f = 0; f < F; ++f) {
                        const size_t ft = static_cast<size_t>(f) * T + static_cast<size_t>(t);
                        const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                        if (opt4) {
                            dx_fwd[tf] = gru_gates_update_64_quant_opt4_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh.data() + static_cast<size_t>(f) * (3 * C),
                                h_blk + static_cast<size_t>(f) * C,
                                ux_fwd + tf * nk64);
                        } else {
                            dx_fwd[tf] = gru_gates_update_64_quant_avx512(
                                st.dprnn_ih.data() + ft * (3 * C),
                                st.dprnn_hh.data() + static_cast<size_t>(f) * (3 * C),
                                blk.inter.bias.data(),
                                h_blk + static_cast<size_t>(f) * C,
                                nullptr,
                                ux_fwd + tf * nk64);
                        }
                    }
                }

                // 2b. fc_inter directly from pre-quantized ux_fwd[T, F] + LayerNorm;
                // final block fuses [F, T] -> [T, F] directly into caller's `out`!
                gemm_pack16_prequant_avx512(blk.fc_inter_w, ux_fwd, dx_fwd, TF, blk.fc_inter_b.data(), st.dprnn_fc.data());
                if (bi + 1 < blocks.size()) {
                    for (int f = 0; f < F; ++f) {
                        for (int t = 0; t < T; ++t) {
                            const size_t ft = static_cast<size_t>(f) * T + static_cast<size_t>(t);
                            const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                            dx_out[ft] = layernorm_64_add_quant_avx512(
                                st.dprnn_fc.data() + tf * C,
                                ft_out + ft * C,
                                blk.ln_inter,
                                ux_out + ft * nk64);
                        }
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        for (int f = 0; f < F; ++f) {
                            const size_t ft = static_cast<size_t>(f) * T + static_cast<size_t>(t);
                            const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                            layernorm_64_add_out_avx512(
                                st.dprnn_fc.data() + tf * C,
                                ft_out + ft * C,
                                out + tf * C,
                                blk.ln_inter);
                        }
                    }
                }
            }
            return;
        }
#endif

        std::memcpy(out, in, static_cast<size_t>(TF) * C * sizeof(float));
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const auto & blk = blocks[bi];
            float * h_blk = h_states + bi * static_cast<size_t>(F) * C;

            // 1a. Intra-fwd: W_ih batched across T*F, W_hh batched across T frames at each bin f!
            gemm_nt_add(blk.intra_fwd.w_ih, out, TF, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            std::memset(st.dprnn_h_t.data(), 0, static_cast<size_t>(T) * C * sizeof(float));
            for (int f = 0; f < F; ++f) {
                if (f == 0) {
                    std::memset(st.dprnn_hh_t.data(), 0, static_cast<size_t>(T) * (3 * C) * sizeof(float));
                } else {
                    gemm_nt_add(blk.intra_fwd.w_hh, st.dprnn_h_t.data(), T, nullptr, st.dprnn_hh_t.data(), use_vnni, use_row_q8);
                }
                for (int t = 0; t < T; ++t) {
                    const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                    float * ht = st.dprnn_h_t.data() + static_cast<size_t>(t) * C;
                    gru_gates_update(st.dprnn_ih.data() + tf * (3 * C),
                                     st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                     blk.intra_fwd.bias.data(),
                                     ht,
                                     C);
                    std::memcpy(st.dprnn_cat.data() + tf * (2 * C), ht, C * sizeof(float));
                }
            }

            // 1b. Intra-bwd: W_ih batched across T*F, W_hh batched across T frames at each bin f!
            gemm_nt_add(blk.intra_bwd.w_ih, out, TF, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            std::memset(st.dprnn_h_t.data(), 0, static_cast<size_t>(T) * C * sizeof(float));
            for (int f = F - 1; f >= 0; --f) {
                if (f == F - 1) {
                    std::memset(st.dprnn_hh_t.data(), 0, static_cast<size_t>(T) * (3 * C) * sizeof(float));
                } else {
                    gemm_nt_add(blk.intra_bwd.w_hh, st.dprnn_h_t.data(), T, nullptr, st.dprnn_hh_t.data(), use_vnni, use_row_q8);
                }
                for (int t = 0; t < T; ++t) {
                    const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                    float * ht = st.dprnn_h_t.data() + static_cast<size_t>(t) * C;
                    gru_gates_update(st.dprnn_ih.data() + tf * (3 * C),
                                     st.dprnn_hh_t.data() + static_cast<size_t>(t) * (3 * C),
                                     blk.intra_bwd.bias.data(),
                                     ht,
                                     C);
                    std::memcpy(st.dprnn_cat.data() + tf * (2 * C) + C, ht, C * sizeof(float));
                }
            }

            // 1c. fc_intra + LayerNorm + residual over all T*F
            gemm_nt_add(blk.fc_intra_w, st.dprnn_cat.data(), TF, blk.fc_intra_b.data(), st.dprnn_fc.data(), use_vnni, use_row_q8);
            for (int i = 0; i < TF; ++i) {
                layernorm_64_add_inplace(st.dprnn_fc.data() + static_cast<size_t>(i) * C, out + static_cast<size_t>(i) * C, blk.ln_intra);
            }

            // 2. Inter-chunk GRU: W_ih batched across T*F, W_hh batched across F for each frame t
            gemm_nt_add(blk.inter.w_ih, out, TF, nullptr, st.dprnn_ih.data(), use_vnni, use_row_q8);
            for (int t = 0; t < T; ++t) {
                gemm_nt_add(blk.inter.w_hh, h_blk, F, nullptr, st.dprnn_hh.data(), use_vnni, use_row_q8);
                for (int f = 0; f < F; ++f) {
                    const size_t tf = static_cast<size_t>(t) * F + static_cast<size_t>(f);
                    gru_gates_update(st.dprnn_ih.data() + tf * (3 * C),
                                     st.dprnn_hh.data() + static_cast<size_t>(f) * (3 * C),
                                     blk.inter.bias.data(),
                                     h_blk + static_cast<size_t>(f) * C,
                                     C);
                }
                std::memcpy(st.dprnn_fwd.data() + static_cast<size_t>(t) * F * C, h_blk, static_cast<size_t>(F) * C * sizeof(float));
            }

            // 2b. fc_inter + LayerNorm + residual over all T*F
            gemm_nt_add(blk.fc_inter_w, st.dprnn_fwd.data(), TF, blk.fc_inter_b.data(), st.dprnn_fc.data(), use_vnni, use_row_q8);
            for (int i = 0; i < TF; ++i) {
                layernorm_64_add_inplace(st.dprnn_fc.data() + static_cast<size_t>(i) * C, out + static_cast<size_t>(i) * C, blk.ln_inter);
            }
        }
    }

    // Run a chunk of `T` consecutive STFT frames (`1 <= T <= chunk_frames`) with batched
    // backbone GRU W_ih projections + zero-alloc causal streaming updates.
    void process_chunk_internal(
        const float *         spec_in,  // [T, freq_bins, 2]
        int                   T,
        float *               spec_out, // [T, freq_bins, 2]
        DpdfNetModel::State & st) const noexcept {
        constexpr int C = 64;
        const int F_bins = cfg.freq_bins;
        const int nb_erb = cfg.nb_erb;
        const int nb_df  = cfg.nb_df;
        const float wnorm     = cfg.wnorm;
        const float inv_wnorm = 1.0f / wnorm;
        const float alpha     = cfg.alpha_norm;
        const float one_m_a   = 1.0f - alpha;

        // Per-frame front-end -> encoder -> decoder (with batched W_ih across chunk for backbone GRUs when T > 1)
        // To keep memory tiny and cache-hot while batching the 5 largest [768, 256] GRU W_ih GEMMs
        // (90% of baseline MACs!), we store T frames of emb_in[256] / e0..e3 / c0 / s_norm when T > 1.
        // For T == 1, direct zero-copy single-frame path!
        const bool batch_backbone = (T > 1);
        if (!batch_backbone) {
            // Single-frame direct path
            for (int t = 0; t < T; ++t) {
                const float * sp = spec_in + static_cast<size_t>(t) * F_bins * 2;
                float *       so = spec_out + static_cast<size_t>(t) * F_bins * 2;

                for (int i = 0; i < F_bins * 2; ++i) st.s_norm[i] = sp[i] * wnorm;

                // 1. Feature extraction + EMA normalization
                if (!cfg.is_48k_hr) {
                    std::fill(st.feat_erb.begin(), st.feat_erb.end(), 0.0f);
                    for (int f = 0; f < F_bins; ++f) {
                        const float re = st.s_norm[2 * f], im = st.s_norm[2 * f + 1];
                        const float pw = re * re + im * im;
                        const float * row = erb_fb.data() + static_cast<size_t>(f) * nb_erb;
                        for (int e = 0; e < nb_erb; ++e) st.feat_erb[e] += pw * row[e];
                    }
                    for (int e = 0; e < nb_erb; ++e) {
                        const float db = 10.0f * std::log10(st.feat_erb[e] + 1e-10f);
                        const float mu = alpha * st.erb_norm[e] + one_m_a * db;
                        st.erb_norm[e] = mu;
                        st.feat_erb[e] = (db - mu) * (1.0f / 40.0f);
                    }
                } else {
                    const float inv_std = 1.0f / (40.0f + 1e-12f);
                    for (int f = 0; f < F_bins; ++f) {
                        const float re = st.s_norm[2 * f], im = st.s_norm[2 * f + 1];
                        const float mag = std::sqrt(re * re + im * im);
                        const float db  = 10.0f * std::log10(mag + 1e-10f);
                        const float mu  = alpha * st.erb_norm[f] + one_m_a * db;
                        st.erb_norm[f]  = mu;
                        st.feat_erb[f]  = (db - mu) * inv_std;
                    }
                }
                for (int f = 0; f < nb_df; ++f) {
                    const float re = st.s_norm[2 * f], im = st.s_norm[2 * f + 1];
                    const float mag = std::sqrt(re * re + im * im);
                    const float sn  = alpha * st.spec_norm[f] + one_m_a * mag;
                    st.spec_norm[f] = sn;
                    const float inv_d = 1.0f / std::sqrt(sn + 1e-12f);
                    st.feat_spec[f]         = re * inv_d;
                    st.feat_spec[nb_df + f] = im * inv_d;
                }

                // 2. Encoder ERB convs (FIFO [3, nb_erb], active F0 = is_48k_hr ? 480 : 32)
                std::memmove(st.erb_conv0_buf.data(), st.erb_conv0_buf.data() + nb_erb, static_cast<size_t>(2 * nb_erb) * sizeof(float));
                std::memcpy(st.erb_conv0_buf.data() + 2 * nb_erb, st.feat_erb.data(), static_cast<size_t>(nb_erb) * sizeof(float));

                for (int f = 0; f < f0; ++f) {
                    float patch[9];
                    for (int kt = 0; kt < 3; ++kt) {
                        const float * row = st.erb_conv0_buf.data() + static_cast<size_t>(kt) * nb_erb;
                        patch[kt * 3 + 0] = (f > 0)      ? row[f - 1] : 0.0f;
                        patch[kt * 3 + 1] =                row[f];
                        patch[kt * 3 + 2] = (f + 1 < f0) ? row[f + 1] : 0.0f;
                    }
                    conv_init_64_relu(patch, 9, enc_erb0_wt.data(), enc_erb0_b.data(), st.e0.data() + static_cast<size_t>(f) * C);
                }
                sep_conv_1x3_relu(enc_erb[0], st.e0.data(), f0, st.e1.data(), f1, st.dw_tmp.data());
                sep_conv_1x3_relu(enc_erb[1], st.e1.data(), f1, st.e2.data(), f2, st.dw_tmp.data());
                sep_conv_1x3_relu(enc_erb[2], st.e2.data(), f2, st.e3.data(), f3, st.dw_tmp.data());
                run_dprnn(dprnn_erb, st.e3.data(), f3, st.e3_dp.data(), st.dprnn_erb_h.data(), st);

                // 3. Encoder DF convs (fused df_conv0 [64, 2, 3, 3] + df_conv1)
                std::memmove(st.df_conv0_buf.data(), st.df_conv0_buf.data() + 2 * nb_df, static_cast<size_t>(4 * nb_df) * sizeof(float));
                std::memcpy(st.df_conv0_buf.data() + 4 * nb_df, st.feat_spec.data(), static_cast<size_t>(2 * nb_df) * sizeof(float));

                for (int f = 0; f < nb_df; ++f) {
                    float patch[18];
                    for (int ch = 0; ch < 2; ++ch) {
                        for (int kt = 0; kt < 3; ++kt) {
                            const float * row = st.df_conv0_buf.data() + static_cast<size_t>(kt * 2 + ch) * nb_df;
                            const int base = ch * 9 + kt * 3;
                            patch[base + 0] = (f > 0)         ? row[f - 1] : 0.0f;
                            patch[base + 1] =                   row[f];
                            patch[base + 2] = (f + 1 < nb_df) ? row[f + 1] : 0.0f;
                        }
                    }
                    conv_init_64_relu(patch, 18, enc_df0_wt.data(), enc_df0_b.data(), st.c0.data() + static_cast<size_t>(f) * C);
                }
                sep_conv_1x3_relu(enc_df1, st.c0.data(), nb_df, st.c1.data(), f_df_half, st.dw_tmp.data());
                run_dprnn(dprnn_df, st.c1.data(), f_df_half, st.c1_dp.data(), st.dprnn_df_h.data(), st);

                // 4. Combine & Encoder SqueezedGRU_S
                grouped_linear(enc_df_fc_emb, st.c1_dp.data(), st.cemb.data(), true, false, use_vnni, use_row_q8);
                if (cfg.is_48k_hr) {
                    grouped_linear(enc_erb_fc_emb, st.e3_dp.data(), st.e_emb.data(), true, false, use_vnni, use_row_q8);
                    std::memcpy(st.comb.data(), st.e_emb.data(), 512 * sizeof(float));
                } else {
                    std::memcpy(st.comb.data(), st.e3_dp.data(), 512 * sizeof(float));
                }
                std::memcpy(st.comb.data() + 512, st.cemb.data(), 512 * sizeof(float));

                grouped_linear(enc_emb_lin_in, st.comb.data(), st.emb_in.data(), true, false, use_vnni, use_row_q8);
                gru_step(enc_emb_g0, st.emb_in.data(), st.enc_gru_h.data(), st.gru_ih_batch.data(), st.gru_hh.data(), use_vnni, use_row_q8);
                grouped_linear(enc_emb_lin_out, st.enc_gru_h.data(), st.emb.data(), true, false, use_vnni, use_row_q8);

                // 5. ERB / Magnitude Mask Decoder
                grouped_linear(erb_dec_lin_in, st.emb.data(), st.d_in.data(), true, false, use_vnni, use_row_q8);
                gru_step(erb_dec_g0, st.d_in.data(),       st.erb_dec_h0.data(), st.gru_ih_batch.data(), st.gru_hh.data(), use_vnni, use_row_q8);
                gru_step(erb_dec_g1, st.erb_dec_h0.data(), st.erb_dec_h1.data(), st.gru_ih_batch.data(), st.gru_hh.data(), use_vnni, use_row_q8);
                grouped_linear(erb_dec_lin_out, st.erb_dec_h1.data(), st.d_emb.data(), true, false, use_vnni, use_row_q8);

                const float * d_e3_ptr = st.d_emb.data();
                if (cfg.is_48k_hr) {
                    grouped_linear(erb_dec_erb_fc_emb, st.d_emb.data(), st.d_e3.data(), true, false, use_vnni, use_row_q8);
                    d_e3_ptr = st.d_e3.data();
                }

                convp_relu_add_64(st.e3.data(), d_e3_ptr, convp_w[3].data(), convp_b[3].data(), st.skip_buf.data(), f3);
                subpixel_conv_1x3_relu(convt[0], st.skip_buf.data(), f3, st.u3.data(), st.dw_tmp.data());

                convp_relu_add_64(st.e2.data(), st.u3.data(), convp_w[2].data(), convp_b[2].data(), st.skip_buf.data(), f2);
                subpixel_conv_1x3_relu(convt[1], st.skip_buf.data(), f2, st.u2.data(), st.dw_tmp.data());

                convp_relu_add_64(st.e1.data(), st.u2.data(), convp_w[1].data(), convp_b[1].data(), st.skip_buf.data(), f1);
                subpixel_conv_1x3_relu(convt[2], st.skip_buf.data(), f1, st.u1.data(), st.dw_tmp.data());

                convp_relu_add_64(st.e0.data(), st.u1.data(), convp_w[0].data(), convp_b[0].data(), st.skip_buf.data(), f0);
                conv0_out_sigmoid(st.skip_buf.data(), f0, conv0_out_wt.data(), conv0_out_b, st.mask_raw.data());

                if (cfg.is_48k_hr) {
                    std::memcpy(st.mask_full.data(), st.mask_raw.data(), static_cast<size_t>(f0) * sizeof(float));
                    st.mask_full[f0] = st.mask_raw[f0 - 2]; // reflect pad by 1 on right
                } else {
                    for (int f = 0; f < F_bins; ++f) {
                        float v = 0.0f;
                        for (int e = 0; e < nb_erb; ++e) v += st.mask_raw[e] * erb_inv_fb[static_cast<size_t>(e) * F_bins + f];
                        st.mask_full[f] = v;
                    }
                }

                // 6. DF Decoder
                grouped_linear(df_dec_lin_in, st.emb.data(), st.df_in.data(), true, false, use_vnni, use_row_q8);
                gru_step(df_dec_g0, st.df_in.data(),     st.df_dec_h0.data(), st.gru_ih_batch.data(), st.gru_hh.data(), use_vnni, use_row_q8);
                gru_step(df_dec_g1, st.df_dec_h0.data(), st.df_dec_h1.data(), st.gru_ih_batch.data(), st.gru_hh.data(), use_vnni, use_row_q8);
                grouped_linear(df_dec_skip, st.emb.data(), st.df_skip_out.data(), false, false, use_vnni, use_row_q8);
                for (int i = 0; i < 256; ++i) st.df_h[i] = st.df_dec_h1[i] + st.df_skip_out[i];
                grouped_linear(df_dec_out, st.df_h.data(), st.df_out_flat.data(), false, true, use_vnni, use_row_q8);

                // df_convp FIFO [5, nb_df, 64]
                const size_t c0_frame_floats = static_cast<size_t>(nb_df) * C;
                std::memmove(st.df_convp_buf.data(), st.df_convp_buf.data() + c0_frame_floats, 4 * c0_frame_floats * sizeof(float));
                std::memcpy(st.df_convp_buf.data() + 4 * c0_frame_floats, st.c0.data(), c0_frame_floats * sizeof(float));

                for (int f = 0; f < nb_df; ++f) {
                    df_convp_bin(st.df_convp_buf.data(), c0_frame_floats, f,
                                 df_convp_w.data(), df_convp_pw.data(), df_convp_pb.data(),
                                 st.df_out_flat.data() + static_cast<size_t>(f) * 10,
                                 st.df_coefs.data() + static_cast<size_t>(f) * 10);
                }

                // 7. Mask (delay=2) + Deep Filtering (coefs delay=2, spec buf=5) + inv_wnorm
                const size_t spec_floats = static_cast<size_t>(F_bins) * 2;
                std::memmove(st.mask_spec_buf.data(), st.mask_spec_buf.data() + spec_floats, 2 * spec_floats * sizeof(float));
                std::memcpy(st.mask_spec_buf.data() + 2 * spec_floats, st.s_norm.data(), spec_floats * sizeof(float));
                const float * s_del = st.mask_spec_buf.data(); // oldest frame (delay=2)

                // Push masked spec into df_spec_buf [5, F_bins, 2]
                std::memmove(st.df_spec_buf.data(), st.df_spec_buf.data() + spec_floats, 4 * spec_floats * sizeof(float));
                float * s_masked_slot = st.df_spec_buf.data() + 4 * spec_floats;
                for (int f = 0; f < F_bins; ++f) {
                    const float mf = st.mask_full[f];
                    s_masked_slot[2 * f]     = s_del[2 * f]     * mf;
                    s_masked_slot[2 * f + 1] = s_del[2 * f + 1] * mf;
                }

                // Push df_coefs into df_coefs_buf [3, nb_df, 10]
                const size_t coef_floats = static_cast<size_t>(nb_df) * 10;
                std::memmove(st.df_coefs_buf.data(), st.df_coefs_buf.data() + coef_floats, 2 * coef_floats * sizeof(float));
                std::memcpy(st.df_coefs_buf.data() + 2 * coef_floats, st.df_coefs.data(), coef_floats * sizeof(float));
                const float * c_del = st.df_coefs_buf.data(); // oldest coefs (delay=2)

                for (int f = 0; f < nb_df; ++f) {
                    const float * cf = c_del + static_cast<size_t>(f) * 10;
                    float re = 0.0f, im = 0.0f;
                    for (int o = 0; o < 5; ++o) {
                        const float * sf = st.df_spec_buf.data() + static_cast<size_t>(o) * spec_floats + 2 * f;
                        const float sr = sf[0], si = sf[1];
                        const float cr = cf[2 * o], ci = cf[2 * o + 1];
                        re += sr * cr - si * ci;
                        im += sr * ci + si * cr;
                    }
                    so[2 * f]     = re * inv_wnorm;
                    so[2 * f + 1] = im * inv_wnorm;
                }
                const float * mid_spec = st.df_spec_buf.data() + 2 * spec_floats;
                for (int f = nb_df; f < F_bins; ++f) {
                    so[2 * f]     = mid_spec[2 * f]     * inv_wnorm;
                    so[2 * f + 1] = mid_spec[2 * f + 1] * inv_wnorm;
                }
            }
            return;
        }

        // ====================================================================
        // Chunked multi-frame path (T > 1): ZERO heap allocations!
        // Batches BOTH DPRNN intra_gru.w_hh (T-way) AND all 5 backbone [768, 256]
        // GRU W_ih GEMMs across T frames while preserving 100% causal equivalence!
        // ====================================================================
        auto & s_norm_all = st.s_norm_all;
        auto & e0_all     = st.e0_all;
        auto & e1_all     = st.e1_all;
        auto & e2_all     = st.e2_all;
        auto & e3_all     = st.e3_all;
        auto & e3_dp_all  = st.e3_dp_all;
        auto & c0_all     = st.c0_all;
        auto & c1_all     = st.c1_all;
        auto & c1_dp_all  = st.c1_dp_all;
        auto & emb_in_all = st.emb_in_all;
        auto & emb_all    = st.emb_all;
        auto & d_in_all   = st.d_in_all;
        auto & erb_h0_all = st.erb_h0_all;
        auto & erb_h1_all = st.erb_h1_all;
        auto & df_in_all  = st.df_in_all;
        auto & df_h0_all  = st.df_h0_all;
        auto & df_h1_all  = st.df_h1_all;

        using Clock = std::chrono::steady_clock;
        auto now = []() { return Clock::now(); };
        auto ms_since = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        // Pass A1: Feature norm + Encoder convs across T frames
        for (int t = 0; t < T; ++t) {
            const auto tp0 = profile_stages ? now() : Clock::time_point{};
            const float * sp = spec_in + static_cast<size_t>(t) * F_bins * 2;
            float * sn_t = s_norm_all.data() + static_cast<size_t>(t) * F_bins * 2;
            for (int i = 0; i < F_bins * 2; ++i) sn_t[i] = sp[i] * wnorm;

            if (!cfg.is_48k_hr) {
                std::fill(st.feat_erb.begin(), st.feat_erb.end(), 0.0f);
                for (int f = 0; f < F_bins; ++f) {
                    const float re = sn_t[2 * f], im = sn_t[2 * f + 1];
                    const float pw = re * re + im * im;
                    const float * row = erb_fb.data() + static_cast<size_t>(f) * nb_erb;
                    for (int e = 0; e < nb_erb; ++e) st.feat_erb[e] += pw * row[e];
                }
                for (int e = 0; e < nb_erb; ++e) {
                    const float db = 10.0f * std::log10(st.feat_erb[e] + 1e-10f);
                    const float mu = alpha * st.erb_norm[e] + one_m_a * db;
                    st.erb_norm[e] = mu;
                    st.feat_erb[e] = (db - mu) * (1.0f / 40.0f);
                }
            } else {
                const float inv_std = 1.0f / (40.0f + 1e-12f);
                for (int f = 0; f < F_bins; ++f) {
                    const float re = sn_t[2 * f], im = sn_t[2 * f + 1];
                    const float mag = std::sqrt(re * re + im * im);
                    const float db  = 10.0f * std::log10(mag + 1e-10f);
                    const float mu  = alpha * st.erb_norm[f] + one_m_a * db;
                    st.erb_norm[f]  = mu;
                    st.feat_erb[f]  = (db - mu) * inv_std;
                }
            }
            for (int f = 0; f < nb_df; ++f) {
                const float re = sn_t[2 * f], im = sn_t[2 * f + 1];
                const float mag = std::sqrt(re * re + im * im);
                const float sn  = alpha * st.spec_norm[f] + one_m_a * mag;
                st.spec_norm[f] = sn;
                const float inv_d = 1.0f / std::sqrt(sn + 1e-12f);
                st.feat_spec[f]         = re * inv_d;
                st.feat_spec[nb_df + f] = im * inv_d;
            }

            const auto tp1 = profile_stages ? now() : Clock::time_point{};
            if (profile_stages) prof_feat_ms += ms_since(tp0, tp1);

            std::memmove(st.erb_conv0_buf.data(), st.erb_conv0_buf.data() + nb_erb, static_cast<size_t>(2 * nb_erb) * sizeof(float));
            std::memcpy(st.erb_conv0_buf.data() + 2 * nb_erb, st.feat_erb.data(), static_cast<size_t>(nb_erb) * sizeof(float));

            float * e0_t = e0_all.data() + static_cast<size_t>(t) * f0 * C;
            float * e1_t = e1_all.data() + static_cast<size_t>(t) * f1 * C;
            float * e2_t = e2_all.data() + static_cast<size_t>(t) * f2 * C;
            float * e3_t = e3_all.data() + static_cast<size_t>(t) * f3 * C;
            for (int f = 0; f < f0; ++f) {
                float patch[9];
                for (int kt = 0; kt < 3; ++kt) {
                    const float * row = st.erb_conv0_buf.data() + static_cast<size_t>(kt) * nb_erb;
                    patch[kt * 3 + 0] = (f > 0)      ? row[f - 1] : 0.0f;
                    patch[kt * 3 + 1] =                row[f];
                    patch[kt * 3 + 2] = (f + 1 < f0) ? row[f + 1] : 0.0f;
                }
                conv_init_64_relu(patch, 9, enc_erb0_wt.data(), enc_erb0_b.data(), e0_t + static_cast<size_t>(f) * C);
            }
            sep_conv_1x3_relu(enc_erb[0], e0_t, f0, e1_t, f1, st.dw_tmp.data());
            sep_conv_1x3_relu(enc_erb[1], e1_t, f1, e2_t, f2, st.dw_tmp.data());
            sep_conv_1x3_relu(enc_erb[2], e2_t, f2, e3_t, f3, st.dw_tmp.data());

            std::memmove(st.df_conv0_buf.data(), st.df_conv0_buf.data() + 2 * nb_df, static_cast<size_t>(4 * nb_df) * sizeof(float));
            std::memcpy(st.df_conv0_buf.data() + 4 * nb_df, st.feat_spec.data(), static_cast<size_t>(2 * nb_df) * sizeof(float));
            float * c0_t = c0_all.data() + static_cast<size_t>(t) * nb_df * C;
            float * c1_t = c1_all.data() + static_cast<size_t>(t) * f_df_half * C;
            for (int f = 0; f < nb_df; ++f) {
                float patch[18];
                for (int ch = 0; ch < 2; ++ch) {
                    for (int kt = 0; kt < 3; ++kt) {
                        const float * row = st.df_conv0_buf.data() + static_cast<size_t>(kt * 2 + ch) * nb_df;
                        const int base = ch * 9 + kt * 3;
                        patch[base + 0] = (f > 0)         ? row[f - 1] : 0.0f;
                        patch[base + 1] =                   row[f];
                        patch[base + 2] = (f + 1 < nb_df) ? row[f + 1] : 0.0f;
                    }
                }
                conv_init_64_relu(patch, 18, enc_df0_wt.data(), enc_df0_b.data(), c0_t + static_cast<size_t>(f) * C);
            }
            sep_conv_1x3_relu(enc_df1, c0_t, nb_df, c1_t, f_df_half, st.dw_tmp.data());
            if (profile_stages) prof_enc_conv_ms += ms_since(tp1, now());
        }

        // Pass A2: Chunk-batched DPRNN (both ERB and DF branches, T-way GEMM reuse!)
        const auto td0 = profile_stages ? now() : Clock::time_point{};
        run_dprnn_chunk(dprnn_erb, e3_all.data(), T, f3,        e3_dp_all.data(), st.dprnn_erb_h.data(), st);
        run_dprnn_chunk(dprnn_df,  c1_all.data(), T, f_df_half, c1_dp_all.data(), st.dprnn_df_h.data(),  st);
        const auto td1 = profile_stages ? now() : Clock::time_point{};
        if (profile_stages) prof_dprnn_ms += ms_since(td0, td1);

        // Pass A3: Combine & enc_emb_lin_in across T frames
        for (int t = 0; t < T; ++t) {
            const float * e3_dp_t = e3_dp_all.data() + static_cast<size_t>(t) * f3 * C;
            const float * c1_dp_t = c1_dp_all.data() + static_cast<size_t>(t) * f_df_half * C;
            grouped_linear(enc_df_fc_emb, c1_dp_t, st.cemb.data(), true, false, use_vnni, use_row_q8);
            if (cfg.is_48k_hr) {
                grouped_linear(enc_erb_fc_emb, e3_dp_t, st.e_emb.data(), true, false, use_vnni, use_row_q8);
                std::memcpy(st.comb.data(), st.e_emb.data(), 512 * sizeof(float));
            } else {
                std::memcpy(st.comb.data(), e3_dp_t, 512 * sizeof(float));
            }
            std::memcpy(st.comb.data() + 512, st.cemb.data(), 512 * sizeof(float));
            grouped_linear(enc_emb_lin_in, st.comb.data(), emb_in_all.data() + static_cast<size_t>(t) * 256, true, false, use_vnni, use_row_q8);
        }

        // Pass B: Batched W_ih GEMM for all 5 backbone [768, 256] GRUs across T frames!
        gemm_nt_add(enc_emb_g0.w_ih, emb_in_all.data(), T, nullptr, st.gru_ih_batch.data(), use_vnni, use_row_q8);
        for (int t = 0; t < T; ++t) {
            gru_step_from_ih(enc_emb_g0, st.gru_ih_batch.data() + static_cast<size_t>(t) * 768, st.enc_gru_h.data(), st.gru_hh.data(), use_vnni, use_row_q8);
            float * et = emb_all.data() + static_cast<size_t>(t) * 512;
            grouped_linear(enc_emb_lin_out, st.enc_gru_h.data(), et, true, false, use_vnni, use_row_q8);
            grouped_linear(erb_dec_lin_in, et, d_in_all.data()  + static_cast<size_t>(t) * 256, true, false, use_vnni, use_row_q8);
            grouped_linear(df_dec_lin_in,  et, df_in_all.data() + static_cast<size_t>(t) * 256, true, false, use_vnni, use_row_q8);
        }

        gemm_nt_add(erb_dec_g0.w_ih, d_in_all.data(), T, nullptr, st.gru_ih_batch.data(), use_vnni, use_row_q8);
        for (int t = 0; t < T; ++t) {
            gru_step_from_ih(erb_dec_g0, st.gru_ih_batch.data() + static_cast<size_t>(t) * 768, st.erb_dec_h0.data(), st.gru_hh.data(), use_vnni, use_row_q8);
            std::memcpy(erb_h0_all.data() + static_cast<size_t>(t) * 256, st.erb_dec_h0.data(), 256 * sizeof(float));
        }
        gemm_nt_add(erb_dec_g1.w_ih, erb_h0_all.data(), T, nullptr, st.gru_ih_batch.data(), use_vnni, use_row_q8);
        for (int t = 0; t < T; ++t) {
            gru_step_from_ih(erb_dec_g1, st.gru_ih_batch.data() + static_cast<size_t>(t) * 768, st.erb_dec_h1.data(), st.gru_hh.data(), use_vnni, use_row_q8);
            std::memcpy(erb_h1_all.data() + static_cast<size_t>(t) * 256, st.erb_dec_h1.data(), 256 * sizeof(float));
        }

        gemm_nt_add(df_dec_g0.w_ih, df_in_all.data(), T, nullptr, st.gru_ih_batch.data(), use_vnni, use_row_q8);
        for (int t = 0; t < T; ++t) {
            gru_step_from_ih(df_dec_g0, st.gru_ih_batch.data() + static_cast<size_t>(t) * 768, st.df_dec_h0.data(), st.gru_hh.data(), use_vnni, use_row_q8);
            std::memcpy(df_h0_all.data() + static_cast<size_t>(t) * 256, st.df_dec_h0.data(), 256 * sizeof(float));
        }
        gemm_nt_add(df_dec_g1.w_ih, df_h0_all.data(), T, nullptr, st.gru_ih_batch.data(), use_vnni, use_row_q8);
        for (int t = 0; t < T; ++t) {
            gru_step_from_ih(df_dec_g1, st.gru_ih_batch.data() + static_cast<size_t>(t) * 768, st.df_dec_h1.data(), st.gru_hh.data(), use_vnni, use_row_q8);
            std::memcpy(df_h1_all.data() + static_cast<size_t>(t) * 256, st.df_dec_h1.data(), 256 * sizeof(float));
        }
        if (profile_stages) prof_backbone_ms += ms_since(td1, now());

        // Pass C: Decoder convs + Mask + Deep Filtering across T frames
        const size_t c0_frame_floats = static_cast<size_t>(nb_df) * C;
        const size_t spec_floats     = static_cast<size_t>(F_bins) * 2;
        const size_t coef_floats     = static_cast<size_t>(nb_df) * 10;

        for (int t = 0; t < T; ++t) {
            const auto tc0 = profile_stages ? now() : Clock::time_point{};
            const float * e0_t = e0_all.data() + static_cast<size_t>(t) * f0 * C;
            const float * e1_t = e1_all.data() + static_cast<size_t>(t) * f1 * C;
            const float * e2_t = e2_all.data() + static_cast<size_t>(t) * f2 * C;
            const float * e3_t = e3_all.data() + static_cast<size_t>(t) * f3 * C;
            const float * c0_t = c0_all.data() + static_cast<size_t>(t) * c0_frame_floats;
            const float * sn_t = s_norm_all.data() + static_cast<size_t>(t) * spec_floats;
            const float * et   = emb_all.data() + static_cast<size_t>(t) * 512;
            float *       so   = spec_out + static_cast<size_t>(t) * spec_floats;

            grouped_linear(erb_dec_lin_out, erb_h1_all.data() + static_cast<size_t>(t) * 256, st.d_emb.data(), true, false, use_vnni, use_row_q8);
            const float * d_e3_ptr = st.d_emb.data();
            if (cfg.is_48k_hr) {
                grouped_linear(erb_dec_erb_fc_emb, st.d_emb.data(), st.d_e3.data(), true, false, use_vnni, use_row_q8);
                d_e3_ptr = st.d_e3.data();
            }

            convp_relu_add_64(e3_t, d_e3_ptr, convp_w[3].data(), convp_b[3].data(), st.skip_buf.data(), f3);
            subpixel_conv_1x3_relu(convt[0], st.skip_buf.data(), f3, st.u3.data(), st.dw_tmp.data());

            convp_relu_add_64(e2_t, st.u3.data(), convp_w[2].data(), convp_b[2].data(), st.skip_buf.data(), f2);
            subpixel_conv_1x3_relu(convt[1], st.skip_buf.data(), f2, st.u2.data(), st.dw_tmp.data());

            convp_relu_add_64(e1_t, st.u2.data(), convp_w[1].data(), convp_b[1].data(), st.skip_buf.data(), f1);
            subpixel_conv_1x3_relu(convt[2], st.skip_buf.data(), f1, st.u1.data(), st.dw_tmp.data());

            convp_relu_add_64(e0_t, st.u1.data(), convp_w[0].data(), convp_b[0].data(), st.skip_buf.data(), f0);
            conv0_out_sigmoid(st.skip_buf.data(), f0, conv0_out_wt.data(), conv0_out_b, st.mask_raw.data());

            if (cfg.is_48k_hr) {
                std::memcpy(st.mask_full.data(), st.mask_raw.data(), static_cast<size_t>(f0) * sizeof(float));
                st.mask_full[f0] = st.mask_raw[f0 - 2];
            } else {
                for (int f = 0; f < F_bins; ++f) {
                    float v = 0.0f;
                    for (int e = 0; e < nb_erb; ++e) v += st.mask_raw[e] * erb_inv_fb[static_cast<size_t>(e) * F_bins + f];
                    st.mask_full[f] = v;
                }
            }

            const auto tc1 = profile_stages ? now() : Clock::time_point{};
            if (profile_stages) prof_dec_conv_ms += ms_since(tc0, tc1);

            grouped_linear(df_dec_skip, et, st.df_skip_out.data(), false, false, use_vnni, use_row_q8);
            const float * dfh1_t = df_h1_all.data() + static_cast<size_t>(t) * 256;
            for (int i = 0; i < 256; ++i) st.df_h[i] = dfh1_t[i] + st.df_skip_out[i];
            grouped_linear(df_dec_out, st.df_h.data(), st.df_out_flat.data(), false, true, use_vnni, use_row_q8);
            const auto tc2 = profile_stages ? now() : Clock::time_point{};
            if (profile_stages) prof_backbone_ms += ms_since(tc1, tc2);

            std::memmove(st.df_convp_buf.data(), st.df_convp_buf.data() + c0_frame_floats, 4 * c0_frame_floats * sizeof(float));
            std::memcpy(st.df_convp_buf.data() + 4 * c0_frame_floats, c0_t, c0_frame_floats * sizeof(float));

            for (int f = 0; f < nb_df; ++f) {
                df_convp_bin(st.df_convp_buf.data(), c0_frame_floats, f,
                             df_convp_w.data(), df_convp_pw.data(), df_convp_pb.data(),
                             st.df_out_flat.data() + static_cast<size_t>(f) * 10,
                             st.df_coefs.data() + static_cast<size_t>(f) * 10);
            }

            std::memmove(st.mask_spec_buf.data(), st.mask_spec_buf.data() + spec_floats, 2 * spec_floats * sizeof(float));
            std::memcpy(st.mask_spec_buf.data() + 2 * spec_floats, sn_t, spec_floats * sizeof(float));
            const float * s_del = st.mask_spec_buf.data();

            std::memmove(st.df_spec_buf.data(), st.df_spec_buf.data() + spec_floats, 4 * spec_floats * sizeof(float));
            float * s_masked_slot = st.df_spec_buf.data() + 4 * spec_floats;
            for (int f = 0; f < F_bins; ++f) {
                const float mf = st.mask_full[f];
                s_masked_slot[2 * f]     = s_del[2 * f]     * mf;
                s_masked_slot[2 * f + 1] = s_del[2 * f + 1] * mf;
            }

            std::memmove(st.df_coefs_buf.data(), st.df_coefs_buf.data() + coef_floats, 2 * coef_floats * sizeof(float));
            std::memcpy(st.df_coefs_buf.data() + 2 * coef_floats, st.df_coefs.data(), coef_floats * sizeof(float));
            const float * c_del = st.df_coefs_buf.data();

            for (int f = 0; f < nb_df; ++f) {
                const float * cf = c_del + static_cast<size_t>(f) * 10;
                float re = 0.0f, im = 0.0f;
                for (int o = 0; o < 5; ++o) {
                    const float * sf = st.df_spec_buf.data() + static_cast<size_t>(o) * spec_floats + 2 * f;
                    const float sr = sf[0], si = sf[1];
                    const float cr = cf[2 * o], ci = cf[2 * o + 1];
                    re += sr * cr - si * ci;
                    im += sr * ci + si * cr;
                }
                so[2 * f]     = re * inv_wnorm;
                so[2 * f + 1] = im * inv_wnorm;
            }
            const float * mid_spec = st.df_spec_buf.data() + 2 * spec_floats;
            for (int f = nb_df; f < F_bins; ++f) {
                so[2 * f]     = mid_spec[2 * f]     * inv_wnorm;
                so[2 * f + 1] = mid_spec[2 * f + 1] * inv_wnorm;
            }
            if (profile_stages) prof_df_convp_ms += ms_since(tc2, now());
        }
        if (profile_stages) prof_frames += T;
    }
};

// ============================================================================
// Public API implementation
// ============================================================================

DpdfNetModel::DpdfNetModel() : impl_(std::make_unique<Impl>()) {}
DpdfNetModel::~DpdfNetModel() = default;
DpdfNetModel::DpdfNetModel(DpdfNetModel &&) noexcept = default;
DpdfNetModel & DpdfNetModel::operator=(DpdfNetModel &&) noexcept = default;

bool DpdfNetModel::is_loaded() const noexcept { return impl_ && impl_->loaded; }
void DpdfNetModel::unload() { if (impl_) impl_->clear(); }
const DpdfNetConfig & DpdfNetModel::config() const noexcept { return impl_->cfg; }
const std::string &   DpdfNetModel::backend_name() const noexcept { return impl_->backend; }
void DpdfNetModel::set_default_natural_options(const DpdfNetNaturalOptions & opts) noexcept {
    if (impl_) impl_->default_natural = opts;
}
const DpdfNetNaturalOptions & DpdfNetModel::default_natural_options() const noexcept {
    static const DpdfNetNaturalOptions kEmpty{};
    return impl_ ? impl_->default_natural : kEmpty;
}

bool DpdfNetModel::is_dpdfnet_gguf(const std::string & gguf_path) {
    gguf_init_params gparams{/*no_alloc=*/true, /*ctx=*/nullptr};
    gguf_context * ctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!ctx) return false;
    const int64_t arch_kid = gguf_find_key(ctx, "general.architecture");
    const bool is_dp = (arch_kid >= 0 && std::string(gguf_get_val_str(ctx, arch_kid)) == "dpdfnet");
    gguf_free(ctx);
    return is_dp;
}

bool DpdfNetModel::load(const std::string & gguf_path, std::string * err) {
    impl_->clear();

    gguf_init_params gparams{/*no_alloc=*/true, /*ctx=*/nullptr};
    gguf_context * ctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!ctx) {
        if (err) *err = "Failed to open DPDFNet GGUF: " + gguf_path;
        return false;
    }

    auto cleanup = [&]() { gguf_free(ctx); };

    const int64_t arch_kid = gguf_find_key(ctx, "general.architecture");
    if (arch_kid < 0 || std::string(gguf_get_val_str(ctx, arch_kid)) != "dpdfnet") {
        if (err) *err = "GGUF is not a dpdfnet model: " + gguf_path;
        cleanup();
        return false;
    }

    auto get_u32 = [&](const char * k, int def) -> int {
        const int64_t id = gguf_find_key(ctx, k);
        return id >= 0 ? static_cast<int>(gguf_get_val_u32(ctx, id)) : def;
    };
    auto get_f32 = [&](const char * k, float def) -> float {
        const int64_t id = gguf_find_key(ctx, k);
        return id >= 0 ? gguf_get_val_f32(ctx, id) : def;
    };
    auto get_str = [&](const char * k, const char * def) -> std::string {
        const int64_t id = gguf_find_key(ctx, k);
        return id >= 0 ? std::string(gguf_get_val_str(ctx, id)) : std::string(def);
    };

    auto & cfg = impl_->cfg;
    cfg.sample_rate    = get_u32("dpdfnet.sample_rate", 16000);
    cfg.n_fft          = get_u32("dpdfnet.n_fft", 320);
    cfg.hop_length     = get_u32("dpdfnet.hop_length", cfg.n_fft / 2);
    cfg.freq_bins      = get_u32("dpdfnet.freq_bins", cfg.n_fft / 2 + 1);
    cfg.nb_erb         = get_u32("dpdfnet.nb_erb", 32);
    cfg.nb_df          = get_u32("dpdfnet.nb_df", 96);
    cfg.conv_ch        = get_u32("dpdfnet.conv_ch", 64);
    cfg.dprnn_blocks   = get_u32("dpdfnet.dprnn_blocks", 0);
    cfg.is_48k_hr      = get_u32("dpdfnet.is_48k_hr", 0) != 0;
    cfg.erb_stride[0]  = get_u32("dpdfnet.erb_stride1", 2);
    cfg.erb_stride[1]  = get_u32("dpdfnet.erb_stride2", 2);
    cfg.erb_stride[2]  = get_u32("dpdfnet.erb_stride3", 1);
    cfg.dec_stride[0]  = get_u32("dpdfnet.dec_stride3", 1);
    cfg.dec_stride[1]  = get_u32("dpdfnet.dec_stride2", 2);
    cfg.dec_stride[2]  = get_u32("dpdfnet.dec_stride1", 2);
    cfg.df_order       = get_u32("dpdfnet.df_order", 5);
    cfg.df_lookahead   = get_u32("dpdfnet.df_lookahead", 2);
    cfg.conv_lookahead = get_u32("dpdfnet.conv_lookahead", 2);
    cfg.alpha_norm     = get_f32("dpdfnet.alpha_norm", 0.98f);
    cfg.wnorm          = get_f32("dpdfnet.wnorm", 1.0f / static_cast<float>(cfg.n_fft));
    cfg.profile        = get_str("dpdfnet.profile", "dpdfnet");
    cfg.quant          = get_str("dpdfnet.quant", "q8_0");

    impl_->f0        = cfg.is_48k_hr ? (cfg.freq_bins - 1) : cfg.nb_erb;
    impl_->f1        = impl_->f0 / cfg.erb_stride[0];
    impl_->f2        = impl_->f1 / cfg.erb_stride[1];
    impl_->f3        = impl_->f2 / cfg.erb_stride[2];
    impl_->f_df_half = cfg.nb_df / 2;

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open GGUF stream: " + gguf_path;
        cleanup();
        return false;
    }
    const size_t data_off = gguf_get_data_offset(ctx);

    bool ok = true;
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "norm.erb_init",  impl_->erb_norm_init, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "norm.spec_init", impl_->spec_norm_init, err);
    if (!cfg.is_48k_hr) {
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "erb.fb",     impl_->erb_fb, err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "erb.inv_fb", impl_->erb_inv_fb, err);
    }

    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.erb_conv0.w", impl_->enc_erb0_w, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.erb_conv0.b", impl_->enc_erb0_b, err);
    for (int i = 0; i < 3; ++i) {
        const std::string p = "enc.erb_conv" + std::to_string(i + 1);
        impl_->enc_erb[i].stride = cfg.erb_stride[i];
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".dw", impl_->enc_erb[i].dw, err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".pw", impl_->enc_erb[i].pw, err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".pb", impl_->enc_erb[i].pb, err);
    }

    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.df_conv0.w", impl_->enc_df0_w, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.df_conv0.b", impl_->enc_df0_b, err);
    impl_->enc_df1.stride = 2;
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.df_conv1.dw", impl_->enc_df1.dw, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.df_conv1.pw", impl_->enc_df1.pw, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "enc.df_conv1.pb", impl_->enc_df1.pb, err);

    auto load_dprnn_branch = [&](const std::string & br, std::vector<DprnnBlockWeights> & dst) -> bool {
        dst.resize(cfg.dprnn_blocks);
        for (int bi = 0; bi < cfg.dprnn_blocks; ++bi) {
            const std::string p = "enc." + br + ".b" + std::to_string(bi);
            auto & b = dst[bi];
            if (!Impl::read_gru(ctx, ifs, data_off, p + ".intra.fwd", 64, 64, b.intra_fwd, err)) return false;
            if (!Impl::read_gru(ctx, ifs, data_off, p + ".intra.bwd", 64, 64, b.intra_bwd, err)) return false;
            if (!Impl::read_matrix_2d(ctx, ifs, data_off, p + ".fc_intra.w", 64, 128, b.fc_intra_w, err)) return false;
            if (b.fc_intra_w.is_q8 && b.fc_intra_w.q8.size() == 64u * 128u) {
                auto split_half = [&](int blk_off, Matrix & dst_m) {
                    dst_m.rows  = 64;
                    dst_m.cols  = 64;
                    dst_m.is_q8 = true;
                    dst_m.q8.resize(64u * 64u);
                    dst_m.d8.resize(64u * 2u);
                    dst_m.c8.resize(64u * 2u);
                    for (int r = 0; r < 64; ++r) {
                        std::memcpy(dst_m.q8.data() + static_cast<size_t>(r) * 64,
                                    b.fc_intra_w.q8.data() + static_cast<size_t>(r) * 128 + static_cast<size_t>(blk_off) * 32,
                                    64);
                        for (int k = 0; k < 2; ++k) {
                            dst_m.d8[static_cast<size_t>(r) * 2 + k] = b.fc_intra_w.d8[static_cast<size_t>(r) * 4 + blk_off + k];
                            dst_m.c8[static_cast<size_t>(r) * 2 + k] = b.fc_intra_w.c8[static_cast<size_t>(r) * 4 + blk_off + k];
                        }
                    }
                    Impl::prepare_row_q8(dst_m);
                };
                split_half(0, b.fc_intra_w_fwd);
                split_half(2, b.fc_intra_w_bwd);
            }
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".fc_intra.b", b.fc_intra_b, err)) return false;
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".ln_intra.w", b.ln_intra.w, err)) return false;
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".ln_intra.b", b.ln_intra.b, err)) return false;
            if (!Impl::read_gru(ctx, ifs, data_off, p + ".inter", 64, 64, b.inter, err)) return false;
            if (!Impl::read_matrix_2d(ctx, ifs, data_off, p + ".fc_inter.w", 64, 64, b.fc_inter_w, err)) return false;
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".fc_inter.b", b.fc_inter_b, err)) return false;
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".ln_inter.w", b.ln_inter.w, err)) return false;
            if (!Impl::read_f32_vec(ctx, ifs, data_off, p + ".ln_inter.b", b.ln_inter.b, err)) return false;
        }
        return true;
    };
    ok = ok && load_dprnn_branch("dprnn_erb", impl_->dprnn_erb);
    ok = ok && load_dprnn_branch("dprnn_df",  impl_->dprnn_df);

    const int df_fc_in_g = (impl_->f_df_half * 64) / 32; // 96 for nb_df=96
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "enc.df_fc_emb", 32, 16, df_fc_in_g, impl_->enc_df_fc_emb, err);
    if (cfg.is_48k_hr) {
        const int erb_fc_in_g = (impl_->f3 * 64) / 32; // 80 for F3=40
        ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "enc.erb_fc_emb", 32, 16, erb_fc_in_g, impl_->enc_erb_fc_emb, err);
    }
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "enc.emb_gru.lin_in",  16, 16, 64, impl_->enc_emb_lin_in, err);
    ok = ok && Impl::read_gru(ctx, ifs, data_off, "enc.emb_gru.g0", 256, 256, impl_->enc_emb_g0, err);
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "enc.emb_gru.lin_out", 16, 32, 16, impl_->enc_emb_lin_out, err);

    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "erb_dec.emb_gru.lin_in",  16, 16, 32, impl_->erb_dec_lin_in, err);
    ok = ok && Impl::read_gru(ctx, ifs, data_off, "erb_dec.emb_gru.g0", 256, 256, impl_->erb_dec_g0, err);
    ok = ok && Impl::read_gru(ctx, ifs, data_off, "erb_dec.emb_gru.g1", 256, 256, impl_->erb_dec_g1, err);
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "erb_dec.emb_gru.lin_out", 16, 32, 16, impl_->erb_dec_lin_out, err);
    if (cfg.is_48k_hr) {
        const int erb_fc_out_g = (impl_->f3 * 64) / 32; // 80
        ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "erb_dec.erb_fc_emb", 32, erb_fc_out_g, 16, impl_->erb_dec_erb_fc_emb, err);
    }

    for (int idx = 0; idx < 4; ++idx) {
        const std::string p = "erb_dec.conv" + std::to_string(idx) + "p";
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".w", impl_->convp_w[idx], err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".b", impl_->convp_b[idx], err);
    }
    const int convt_ids[3] = {3, 2, 1};
    for (int i = 0; i < 3; ++i) {
        const std::string p = "erb_dec.convt" + std::to_string(convt_ids[i]);
        impl_->convt[i].fstride = cfg.dec_stride[i];
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".dw", impl_->convt[i].dw, err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".pw", impl_->convt[i].pw, err);
        ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, p + ".pb", impl_->convt[i].pb, err);
    }
    std::vector<float> b_out_v;
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "erb_dec.conv0_out.w", impl_->conv0_out_w, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "erb_dec.conv0_out.b", b_out_v, err);
    if (ok && !b_out_v.empty()) impl_->conv0_out_b = b_out_v[0];

    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "df_dec.df_gru.lin_in", 8, 32, 64, impl_->df_dec_lin_in, err);
    ok = ok && Impl::read_gru(ctx, ifs, data_off, "df_dec.df_gru.g0", 256, 256, impl_->df_dec_g0, err);
    ok = ok && Impl::read_gru(ctx, ifs, data_off, "df_dec.df_gru.g1", 256, 256, impl_->df_dec_g1, err);
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "df_dec.df_skip", 16, 16, 32, impl_->df_dec_skip, err);
    const int df_out_g = (cfg.nb_df * cfg.df_order * 2) / 16; // 60 for nb_df=96
    ok = ok && Impl::read_grouped_linear(ctx, ifs, data_off, "df_dec.df_out",  16, df_out_g, 16, impl_->df_dec_out, err);

    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "df_dec.convp.w",  impl_->df_convp_w, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "df_dec.convp.pw", impl_->df_convp_pw, err);
    ok = ok && Impl::read_f32_vec(ctx, ifs, data_off, "df_dec.convp.pb", impl_->df_convp_pb, err);

    cleanup();
    if (!ok) {
        impl_->clear();
        return false;
    }

    // Prepare transposed SIMD conv layouts once at load()
    impl_->enc_erb0_wt.resize(9 * 64);
    for (int oc = 0; oc < 64; ++oc) {
        for (int k = 0; k < 9; ++k) impl_->enc_erb0_wt[k * 64 + oc] = impl_->enc_erb0_w[oc * 9 + k];
    }
    impl_->enc_df0_wt.resize(18 * 64);
    for (int oc = 0; oc < 64; ++oc) {
        for (int k = 0; k < 18; ++k) impl_->enc_df0_wt[k * 64 + oc] = impl_->enc_df0_w[oc * 18 + k];
    }
    for (int i = 0; i < 3; ++i) impl_->enc_erb[i].prepare_simd();
    impl_->enc_df1.prepare_simd();
    for (int i = 0; i < 3; ++i) impl_->convt[i].prepare_simd();
    impl_->conv0_out_wt.resize(3 * 64);
    for (int c = 0; c < 64; ++c) {
        impl_->conv0_out_wt[0 * 64 + c] = impl_->conv0_out_w[c * 3 + 0];
        impl_->conv0_out_wt[1 * 64 + c] = impl_->conv0_out_w[c * 3 + 1];
        impl_->conv0_out_wt[2 * 64 + c] = impl_->conv0_out_w[c * 3 + 2];
    }

    impl_->fft.init(cfg.n_fft);
    impl_->use_vnni       = env_flag_enabled("GGML_ARIFI_DPDFNET_VNNI", true);
    impl_->use_row_q8     = env_flag_enabled("GGML_ARIFI_DPDFNET_ROW_Q8", true);
    impl_->use_opt2       = env_flag_enabled("GGML_ARIFI_DPDFNET_OPT2", true);
    impl_->use_opt4       = env_flag_enabled("GGML_ARIFI_DPDFNET_OPT4", true);
    impl_->profile_stages = env_flag_enabled("GGML_ARIFI_DPDFNET_PROFILE", false);
    impl_->chunk_frames   = std::clamp(env_int_or("GGML_ARIFI_DPDFNET_CHUNK", 8), 1, 32);

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const bool use_pack16 = env_flag_enabled("GGML_ARIFI_DPDFNET_PACK16", true);
    impl_->backend = impl_->use_vnni ? (impl_->use_row_q8 ? (use_pack16 ? "CPU-AVX512-VNNI512-P16" : "CPU-AVX512-VNNI512") : "CPU-AVX512-VNNI") : "CPU-AVX512F";
#elif defined(__AVX512F__)
    impl_->backend = "CPU-AVX512F";
#elif defined(__AVX2__)
    const bool use_pack16 = env_flag_enabled("GGML_ARIFI_DPDFNET_PACK16", true);
#if defined(LLAMA_VOICE_DPDFNET_RT_AVX512)
    if (impl_->use_vnni && impl_->use_row_q8 && use_pack16 && cpu_has_avx512_vnni_rt()) {
        impl_->backend = "CPU-AVX512-VNNI512-P16(RT)";
    } else
#endif
    {
        impl_->backend = impl_->use_vnni ? ((impl_->use_row_q8 && use_pack16) ? "CPU-AVX2-P16" : "CPU-AVX2-INT8") : "CPU-AVX2";
    }
#elif defined(__ARM_NEON)
    const bool use_pack16 = env_flag_enabled("GGML_ARIFI_DPDFNET_PACK16", true);
#if defined(__ARM_FEATURE_DOTPROD)
    impl_->backend = (impl_->use_vnni && impl_->use_row_q8 && use_pack16) ? "CPU-NEON-SDOT-P16" : "CPU-NEON";
#else
    (void)use_pack16;
    impl_->backend = "CPU-NEON";
#endif
#else
    impl_->backend = "CPU";
#endif
    impl_->loaded = true;
    return true;
}

void DpdfNetModel::StateDeleter::operator()(State * p) const noexcept {
    delete p;
}

DpdfNetModel::StatePtr DpdfNetModel::make_state() const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::make_state called before load()");
    StatePtr st(new State());
    const auto & c = impl_->cfg;
    const int C = 64;
    const int max_dp_f = std::max(impl_->f3, impl_->f_df_half);

    st->erb_norm.resize(c.nb_erb);
    st->spec_norm.resize(c.nb_df);
    st->erb_conv0_buf.resize(static_cast<size_t>(3) * c.nb_erb);
    st->df_conv0_buf.resize(static_cast<size_t>(3) * 2 * c.nb_df);
    st->dprnn_erb_h.resize(static_cast<size_t>(c.dprnn_blocks) * impl_->f3 * C);
    st->dprnn_df_h.resize(static_cast<size_t>(c.dprnn_blocks) * impl_->f_df_half * C);
    st->enc_gru_h.resize(256);
    st->erb_dec_h0.resize(256);
    st->erb_dec_h1.resize(256);
    st->df_dec_h0.resize(256);
    st->df_dec_h1.resize(256);
    st->df_convp_buf.resize(static_cast<size_t>(5) * c.nb_df * C);
    st->mask_spec_buf.resize(static_cast<size_t>(3) * c.freq_bins * 2);
    st->df_coefs_buf.resize(static_cast<size_t>(3) * c.nb_df * 10);
    st->df_spec_buf.resize(static_cast<size_t>(5) * c.freq_bins * 2);

    st->s_norm.resize(static_cast<size_t>(c.freq_bins) * 2);
    st->feat_erb.resize(c.nb_erb);
    st->feat_spec.resize(static_cast<size_t>(2) * c.nb_df);
    st->e0.resize(static_cast<size_t>(impl_->f0) * C);
    st->e1.resize(static_cast<size_t>(impl_->f1) * C);
    st->e2.resize(static_cast<size_t>(impl_->f2) * C);
    st->e3.resize(static_cast<size_t>(impl_->f3) * C);
    st->e3_dp.resize(static_cast<size_t>(impl_->f3) * C);
    st->c0.resize(static_cast<size_t>(c.nb_df) * C);
    st->c1.resize(static_cast<size_t>(impl_->f_df_half) * C);
    st->c1_dp.resize(static_cast<size_t>(impl_->f_df_half) * C);
    st->u3.resize(static_cast<size_t>(impl_->f2) * C);
    st->u2.resize(static_cast<size_t>(impl_->f1) * C);
    st->u1.resize(static_cast<size_t>(impl_->f0) * C);
    st->skip_buf.resize(static_cast<size_t>(impl_->f0) * C);
    st->mask_raw.resize(impl_->f0);
    st->mask_full.resize(c.freq_bins);
    st->cemb.resize(512);
    st->e_emb.resize(512);
    st->comb.resize(1024);
    st->emb_in.resize(256);
    st->emb.resize(512);
    st->d_in.resize(256);
    st->d_emb.resize(512);
    st->d_e3.resize(static_cast<size_t>(impl_->f3) * C);
    st->df_in.resize(256);
    st->df_h.resize(256);
    st->df_skip_out.resize(256);
    st->df_out_flat.resize(static_cast<size_t>(c.nb_df) * 10);
    st->df_coefs.resize(static_cast<size_t>(c.nb_df) * 10);

    const int max_ch = std::max(8, impl_->chunk_frames);
    st->dprnn_ih.resize(static_cast<size_t>(max_ch) * max_dp_f * 3 * C);
    st->dprnn_hh.resize(static_cast<size_t>(max_dp_f) * 3 * C);
    st->dprnn_fwd.resize(static_cast<size_t>(max_ch) * max_dp_f * C);
    st->dprnn_bwd.resize(static_cast<size_t>(max_dp_f) * C);
    st->dprnn_cat.resize(static_cast<size_t>(max_ch) * max_dp_f * 2 * C);
    st->dprnn_fc.resize(static_cast<size_t>(max_ch) * max_dp_f * C);
    st->dprnn_h_t.resize(static_cast<size_t>(max_ch) * C);
    st->dprnn_hh_t.resize(static_cast<size_t>(max_ch) * 3 * C);
    st->dprnn_ux_out.resize(static_cast<size_t>(max_ch) * max_dp_f * (C >> 2));
    st->dprnn_dx_out.resize(static_cast<size_t>(max_ch) * max_dp_f);
    st->dprnn_ux_h.resize(static_cast<size_t>(std::max(max_ch, max_dp_f)) * (C >> 2));
    st->dprnn_dx_h.resize(static_cast<size_t>(std::max(max_ch, max_dp_f)));
    st->dprnn_ux_fwd.resize(static_cast<size_t>(max_ch) * max_dp_f * (C >> 2));
    st->dprnn_dx_fwd.resize(static_cast<size_t>(max_ch) * max_dp_f);
    st->dprnn_ux_bwd.resize(static_cast<size_t>(max_ch) * max_dp_f * (C >> 2));
    st->dprnn_dx_bwd.resize(static_cast<size_t>(max_ch) * max_dp_f);
    st->gru_ih_batch.resize(static_cast<size_t>(max_ch) * 768);
    st->gru_hh.resize(768);
    st->dw_tmp.resize(static_cast<size_t>(std::max(impl_->f0, c.nb_df)) * C);
    st->s_norm_all.resize(static_cast<size_t>(max_ch) * c.freq_bins * 2);
    st->e0_all.resize(static_cast<size_t>(max_ch) * impl_->f0 * C);
    st->e1_all.resize(static_cast<size_t>(max_ch) * impl_->f1 * C);
    st->e2_all.resize(static_cast<size_t>(max_ch) * impl_->f2 * C);
    st->e3_all.resize(static_cast<size_t>(max_ch) * impl_->f3 * C);
    st->e3_dp_all.resize(static_cast<size_t>(max_ch) * impl_->f3 * C);
    st->c0_all.resize(static_cast<size_t>(max_ch) * c.nb_df * C);
    st->c1_all.resize(static_cast<size_t>(max_ch) * impl_->f_df_half * C);
    st->c1_dp_all.resize(static_cast<size_t>(max_ch) * impl_->f_df_half * C);
    st->emb_in_all.resize(static_cast<size_t>(max_ch) * 256);
    st->emb_all.resize(static_cast<size_t>(max_ch) * 512);
    st->d_in_all.resize(static_cast<size_t>(max_ch) * 256);
    st->erb_h0_all.resize(static_cast<size_t>(max_ch) * 256);
    st->erb_h1_all.resize(static_cast<size_t>(max_ch) * 256);
    st->df_in_all.resize(static_cast<size_t>(max_ch) * 256);
    st->df_h0_all.resize(static_cast<size_t>(max_ch) * 256);
    st->df_h1_all.resize(static_cast<size_t>(max_ch) * 256);
    st->fft_scr_re.resize(c.n_fft);
    st->fft_scr_im.resize(c.n_fft);
    st->fft_full_re.resize(c.n_fft);
    st->fft_full_im.resize(c.n_fft);
    st->fft_win_in.resize(c.n_fft);
    st->fft_out_t.resize(c.n_fft);
    st->stream_ola_tail.resize(c.hop_length);
    st->stream_spec_in_ring.assign(static_cast<size_t>(4) * static_cast<size_t>(c.freq_bins) * 2u, 0.0f);

    reset_state(*st);
    return st;
}

void DpdfNetModel::reset_state(State & st) const {
    if (!is_loaded()) return;
    std::copy(impl_->erb_norm_init.begin(),  impl_->erb_norm_init.end(),  st.erb_norm.begin());
    std::copy(impl_->spec_norm_init.begin(), impl_->spec_norm_init.end(), st.spec_norm.begin());
    std::fill(st.erb_conv0_buf.begin(), st.erb_conv0_buf.end(), 0.0f);
    std::fill(st.df_conv0_buf.begin(),  st.df_conv0_buf.end(),  0.0f);
    std::fill(st.dprnn_erb_h.begin(),   st.dprnn_erb_h.end(),   0.0f);
    std::fill(st.dprnn_df_h.begin(),    st.dprnn_df_h.end(),    0.0f);
    std::fill(st.enc_gru_h.begin(),     st.enc_gru_h.end(),     0.0f);
    std::fill(st.erb_dec_h0.begin(),    st.erb_dec_h0.end(),    0.0f);
    std::fill(st.erb_dec_h1.begin(),    st.erb_dec_h1.end(),    0.0f);
    std::fill(st.df_dec_h0.begin(),     st.df_dec_h0.end(),     0.0f);
    std::fill(st.df_dec_h1.begin(),     st.df_dec_h1.end(),     0.0f);
    std::fill(st.df_convp_buf.begin(),  st.df_convp_buf.end(),  0.0f);
    std::fill(st.mask_spec_buf.begin(), st.mask_spec_buf.end(), 0.0f);
    std::fill(st.df_coefs_buf.begin(),  st.df_coefs_buf.end(),  0.0f);
    std::fill(st.df_spec_buf.begin(),   st.df_spec_buf.end(),   0.0f);
    std::fill(st.stream_ola_tail.begin(), st.stream_ola_tail.end(), 0.0f);
    st.stream_raw_in.clear();
    st.stream_model_buf.clear();
    st.stream_out_model.clear();
    st.stream_frames_done    = 0;
    st.stream_popped_samples = 0;
    st.stream_started        = false;
    st.stream_infer_ms       = 0.0;
    std::fill(st.stream_spec_in_ring.begin(), st.stream_spec_in_ring.end(), 0.0f);
    st.stream_spec_ring_pos    = 0;
    st.stream_spec_ring_seen   = 0;
    st.stream_adapt_snr_db_ema    = 12.0f;
    st.stream_adapt_snr_init      = false;
    st.stream_adapt_attn_sum_db   = 0.0;
    st.stream_adapt_active_frames = 0;
    st.stream_adapt_max_attn_db   = 0.0f;
}

void DpdfNetModel::process_spec_frames(
    const float * spec_in,
    int           n_frames,
    float *       spec_out,
    State &       state) const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::process_spec_frames called before load()");
    const int F2 = impl_->cfg.freq_bins * 2;
    const int ch = impl_->chunk_frames;
    int pos = 0;
    while (pos < n_frames) {
        const int take = std::min(ch, n_frames - pos);
        impl_->process_chunk_internal(
            spec_in  + static_cast<size_t>(pos) * F2,
            take,
            spec_out + static_cast<size_t>(pos) * F2,
            state);
        pos += take;
    }
    if (impl_->profile_stages && impl_->prof_frames > 0) {
        const double inv = 1.0 / static_cast<double>(impl_->prof_frames);
        const double tot = (impl_->prof_feat_ms + impl_->prof_enc_conv_ms + impl_->prof_dprnn_ms +
                            impl_->prof_backbone_ms + impl_->prof_dec_conv_ms + impl_->prof_df_convp_ms) * inv;
        std::fprintf(stderr,
                     "[dpdfnet profile %d frames] total=%.4f ms/f | feat=%.4f (%.0f%%) enc_conv=%.4f (%.0f%%) dprnn=%.4f (%.0f%%) backbone=%.4f (%.0f%%) dec_conv=%.4f (%.0f%%) df_convp+apply=%.4f (%.0f%%)\n",
                     impl_->prof_frames, tot,
                     impl_->prof_feat_ms * inv, 100.0 * impl_->prof_feat_ms * inv / tot,
                     impl_->prof_enc_conv_ms * inv, 100.0 * impl_->prof_enc_conv_ms * inv / tot,
                     impl_->prof_dprnn_ms * inv, 100.0 * impl_->prof_dprnn_ms * inv / tot,
                     impl_->prof_backbone_ms * inv, 100.0 * impl_->prof_backbone_ms * inv / tot,
                     impl_->prof_dec_conv_ms * inv, 100.0 * impl_->prof_dec_conv_ms * inv / tot,
                     impl_->prof_df_convp_ms * inv, 100.0 * impl_->prof_df_convp_ms * inv / tot);
        impl_->prof_feat_ms = impl_->prof_enc_conv_ms = impl_->prof_dprnn_ms = 0.0;
        impl_->prof_backbone_ms = impl_->prof_dec_conv_ms = impl_->prof_df_convp_ms = 0.0;
        impl_->prof_frames = 0;
    }
}

std::vector<float> DpdfNetModel::denoise(
    std::span<const float> audio_mono,
    int                    sample_rate,
    float                  attn_limit_db,
    DpdfNetStats *         stats) const {
    return denoise(audio_mono, sample_rate, attn_limit_db, default_natural_options(), stats);
}

namespace {

void apply_natural_stft_postfilter(
    const float *                 spec_in,
    float *                       spec_out,
    int                           n_frames,
    int                           freq_bins,
    int                           model_sr,
    int                           n_fft,
    const DpdfNetNaturalOptions & opt) {
    if (!opt.enabled || n_frames <= 4 || freq_bins < 5) return;

    constexpr int   kOffset = 4; // Exact 4-hop DPDFNet causal lookahead alignment
    constexpr float kPi     = 3.14159265358979323846f;
    constexpr float kTwoPi  = 6.28318530717958647692f;
    constexpr float kLn10Div20 = 0.11512925464970229f;

    const float df_hz     = static_cast<float>(model_sr) / static_cast<float>(n_fft);
    const float eps_nn    = std::max(0.0f, opt.eps_nn);
    const float beta_max  = std::clamp(opt.beta_shrink, 0.0f, 0.50f);
    const float spk_damp  = std::clamp(opt.sparkle_damp, 0.0f, 1.0f);
    const bool  use_floor = (opt.comfort_floor_db > -80.0f);
    const float floor_lin = use_floor ? std::pow(10.0f, opt.comfort_floor_db / 20.0f) : 0.0f;

    std::vector<float> freqs(static_cast<size_t>(freq_bins));
    std::vector<float> eq_pres(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> eq_lo(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> hf_roll(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> reg_mask(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> air_shape(static_cast<size_t>(freq_bins), 0.0f);

    int k_sp_lo = 1, k_sp_hi = std::max(2, freq_bins - 1);
    int k_lo_lo = 1, k_lo_hi = std::max(2, freq_bins - 1);
    int k_hi_lo = 1, k_hi_hi = std::max(2, freq_bins - 1);
    double air_e2 = 0.0;
    const float f_nyq_lim = static_cast<float>(model_sr) * 0.44f;
    const float f_hi_top  = std::min(6200.0f, f_nyq_lim);

    for (int k = 0; k < freq_bins; ++k) {
        const float f = static_cast<float>(k) * df_hz;
        freqs[static_cast<size_t>(k)] = f;
        if (f < 80.0f)    k_sp_lo = k + 1;
        if (f <= 3800.0f) k_sp_hi = k;
        if (f < 90.0f)    k_lo_lo = k + 1;
        if (f <= 420.0f)  k_lo_hi = k;
        if (f < 1400.0f)  k_hi_lo = k + 1;
        if (f <= f_hi_top) k_hi_hi = k;

        // Smooth vocal presence bell ONLY in 1.2 -> 6.8 kHz (drops cleanly to 0 before noisy-phase ERB air!)
        if (f > 1200.0f && f < 6800.0f) {
            const float u = (f - 1200.0f) / 5600.0f;
            eq_pres[static_cast<size_t>(k)] = std::pow(std::max(0.0f, std::sin(kPi * u)), 1.2f);
        }

        // Smooth raised-cosine de-boom low-shelf (80 -> 280 Hz rolloff)
        if (f <= 80.0f) {
            eq_lo[static_cast<size_t>(k)] = 1.0f;
        } else if (f < 280.0f) {
            eq_lo[static_cast<size_t>(k)] = 0.5f * (1.0f + std::cos(kPi * (f - 80.0f) / 200.0f));
        }

        // Noisy-phase high-frequency de-fizz rolloff (> 7.0 kHz on 48 kHz HR models only, where
        // real-valued ERB masks retain noisy fan phase; leaves 16 kHz Nyquist band untouched!)
        if (model_sr > 20000 && f > 7000.0f) {
            hf_roll[static_cast<size_t>(k)] = std::clamp((f - 7000.0f) / 4000.0f, 0.0f, 1.0f);
        }

        // High-band anti-metallic gain regularization ramp (> 4.2 kHz, right at the 4.8 kHz DF->ERB boundary)
        if (f > 4200.0f) {
            reg_mask[static_cast<size_t>(k)] = std::clamp((f - 4200.0f) / 1400.0f, 0.0f, 1.0f);
        }

        // Warm hum-free pink room-air comfort envelope (180..3800 Hz, zero metallic hiss > 4 kHz)
        if (use_floor && f >= 180.0f && f <= std::min(3800.0f, f_nyq_lim)) {
            const float hp = std::min(1.0f, (f - 180.0f) / 180.0f);
            const float lp = std::exp(-std::max(0.0f, f - 1600.0f) / 1200.0f);
            const float a  = hp * lp / std::sqrt(f);
            air_shape[static_cast<size_t>(k)] = a;
            air_e2 += static_cast<double>(a) * static_cast<double>(a);
        }
    }
    if (use_floor && air_e2 > 1e-18) {
        const float inv_rms = 1.0f / static_cast<float>(std::sqrt(air_e2 / static_cast<double>(freq_bins)));
        for (float & a : air_shape) a *= inv_rms;
    }
    k_sp_lo = std::clamp(k_sp_lo, 0, freq_bins - 1);
    k_sp_hi = std::clamp(k_sp_hi, k_sp_lo, freq_bins - 1);
    k_lo_lo = std::clamp(k_lo_lo, 0, freq_bins - 1);
    k_lo_hi = std::clamp(k_lo_hi, k_lo_lo, freq_bins - 1);
    k_hi_lo = std::clamp(k_hi_lo, 0, freq_bins - 1);
    k_hi_hi = std::clamp(k_hi_hi, k_hi_lo, freq_bins - 1);

    const float inv_sp_n = 1.0f / static_cast<float>(k_sp_hi - k_sp_lo + 1);
    const float inv_lo_n = 1.0f / static_cast<float>(k_lo_hi - k_lo_lo + 1);
    const float inv_hi_n = 1.0f / static_cast<float>(k_hi_hi - k_hi_lo + 1);

    std::vector<float> prev_gain(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> g_raw(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> g_reg(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> mag_x(static_cast<size_t>(freq_bins), 0.0f);
    std::vector<float> mag_y(static_cast<size_t>(freq_bins), 0.0f);

    float frm_snr_ema    = 0.0f;
    bool  has_snr_init   = false;
    float sp_env         = 0.0f;
    float def_ema        = 0.0f;
    bool  has_def_init   = false;
    float speech_pow_ema = 0.0f;

    uint32_t rng_state = 0x20261208u;
    auto next_angle = [&]() noexcept -> float {
        uint32_t x = rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rng_state = x;
        return static_cast<float>(x & 0x00FFFFFFu) * (kTwoPi / 16777216.0f);
    };

    const size_t F2 = static_cast<size_t>(freq_bins) * 2;
    for (int f = kOffset; f < n_frames; ++f) {
        const float * X = spec_in  + static_cast<size_t>(f - kOffset) * F2;
        float *       Y = spec_out + static_cast<size_t>(f) * F2;

        double sig_e_sum = 0.0;
        double noi_e_sum = 0.0;
        double g_lo_sum  = 0.0;
        double g_hi_sum  = 0.0;

        for (int k = 0; k < freq_bins; ++k) {
            const size_t ks = static_cast<size_t>(k);
            const float xr = X[2 * k], xi = X[2 * k + 1];
            const float yr = Y[2 * k], yi = Y[2 * k + 1];
            const float mx = std::sqrt(xr * xr + xi * xi) + 1e-12f;
            const float y_pow = yr * yr + yi * yi;
            const float my = std::sqrt(y_pow);
            const float gr = std::clamp(my / mx, 0.0f, 1.5f);
            mag_x[ks] = mx;
            mag_y[ks] = my;
            g_raw[ks] = gr;

            if (k >= k_sp_lo && k <= k_sp_hi) {
                // Phase-invariant magnitude-suppression SNR: immune to sub-sample DF filter phase shifts on clean speech!
                const float dm = std::max(0.0f, mx - my);
                sig_e_sum += static_cast<double>(y_pow);
                noi_e_sum += static_cast<double>(dm * dm);
            }
            if (k >= k_lo_lo && k <= k_lo_hi) g_lo_sum += static_cast<double>(gr);
            if (k >= k_hi_lo && k <= k_hi_hi) g_hi_sum += static_cast<double>(gr);
        }

        const float sig_e    = static_cast<float>(sig_e_sum) * inv_sp_n;
        const float noi_e    = static_cast<float>(noi_e_sum) * inv_sp_n + 1e-12f;
        const float g_lo        = static_cast<float>(g_lo_sum) * inv_lo_n;
        const float g_hi        = static_cast<float>(g_hi_sum) * inv_hi_n;
        const float frm_sp_inst = std::clamp((g_lo - 0.18f) / 0.40f, 0.0f, 1.0f);
        // Only update frame SNR EMA on non-silent frames (prevents clean-speech pauses from collapsing SNR to 0!)
        if (sig_e > 1e-7f || noi_e > 1e-6f) {
            const float snr_inst = sig_e / noi_e;
            frm_snr_ema = has_snr_init ? (0.75f * frm_snr_ema + 0.25f * snr_inst) : snr_inst;
            has_snr_init = true;
        }
        sp_env = (frm_sp_inst > sp_env) ? std::max(frm_sp_inst, 0.88f * sp_env)
                                        : (0.90f * sp_env + 0.10f * frm_sp_inst);
        if (frm_sp_inst > 0.35f) {
            // Only count high-band attenuation deficit when high-band was genuinely attenuated (not clean speech!)
            const float atten_guard = std::clamp((0.92f - g_hi) / 0.14f, 0.0f, 1.0f);
            const float d_inst = std::clamp(g_lo - g_hi, 0.0f, 0.55f) * atten_guard;
            def_ema = has_def_init ? (0.94f * def_ema + 0.06f * d_inst) : d_inst;
            has_def_init = true;
        }

        // Precompute frame-level controls
        const bool  do_gm   = (eps_nn > 0.0f && frm_snr_ema > 28.0f);
        const float w_gm_f  = do_gm ? std::clamp((frm_snr_ema - 28.0f) * (eps_nn / 12.0f), 0.0f, 0.70f) : 0.0f;
        const float heavy   = std::clamp((22.0f - frm_snr_ema) / 16.0f, 0.0f, 1.0f);
        const bool  do_spk  = (spk_damp > 0.0f && frm_snr_ema < 24.0f);
        const bool  do_reg  = (spk_damp > 0.0f && heavy > 0.05f);
        const float eff_def = std::max(0.0f, def_ema - 0.03f) * heavy * sp_env;
        const float pres_db = (beta_max > 0.0f) ? std::min(1.15f, eff_def * (beta_max * 20.0f)) : 0.0f;
        const float lo_db   = (beta_max > 0.0f) ? std::min(0.85f, eff_def * (beta_max * 7.0f))  : 0.0f;
        const float defizz_db = (beta_max > 0.0f) ? (5.5f * (beta_max / 0.35f) * heavy * sp_env) : 0.0f;
        const bool  do_tilt = (pres_db > 1e-4f || lo_db > 1e-4f || defizz_db > 1e-4f);

        // Precompute 3-tap frequency + asymmetric temporal gain regularization (> 3.6 kHz under heavy noise)
        if (do_reg) {
            const float fw = 0.12f * (spk_damp / 0.50f) * heavy;
            const float tr = 0.06f * (spk_damp / 0.50f) * heavy;
            g_reg[0] = g_raw[0];
            g_reg[static_cast<size_t>(freq_bins - 1)] = g_raw[static_cast<size_t>(freq_bins - 1)];
            for (int k = 1; k < freq_bins - 1; ++k) {
                const size_t ks = static_cast<size_t>(k);
                const float  rm = reg_mask[ks];
                if (rm <= 0.0f) {
                    g_reg[ks] = g_raw[ks];
                    continue;
                }
                const float gf = (1.0f - 2.0f * fw) * g_raw[ks] + fw * (g_raw[ks - 1] + g_raw[ks + 1]);
                float ge = (1.0f - rm) * g_raw[ks] + rm * gf;
                const float ab = tr * rm;
                if (ge < prev_gain[ks]) {
                    ge = ab * prev_gain[ks] + (1.0f - ab) * ge;
                } else {
                    ge = 0.05f * prev_gain[ks] + 0.95f * ge;
                }
                g_reg[ks] = ge;
            }
        }

        double out_pow_sum = 0.0;
        for (int k = 0; k < freq_bins; ++k) {
            const size_t ks = static_cast<size_t>(k);
            float yr_out    = Y[2 * k];
            float yi_out    = Y[2 * k + 1];
            const float gr  = g_raw[ks];

            // 1. Clean/high-SNR magnitude-preserving transparency (> +14.5 dB magnitude SNR only;
            //    preserves DPDFNet's exact phase alignment so zero phase comb on clean 48 kHz speech!)
            if (do_gm && gr > 0.65f && mag_y[ks] > 1e-12f) {
                const float sp_g  = std::clamp((gr - 0.65f) / 0.30f, 0.0f, 1.0f);
                const float w_raw = std::clamp(w_gm_f * sp_g, 0.0f, 0.70f);
                const float target_m = (1.0f - w_raw) * mag_y[ks] + w_raw * mag_x[ks];
                const float sc = target_m / mag_y[ks];
                yr_out *= sc;
                yi_out *= sc;
            }

            // 2a. Anti-metallic 2D gain regularization (> 2.2 kHz under heavy noise)
            if (do_reg && reg_mask[ks] > 0.0f && gr > 0.06f) {
                const float ratio     = std::clamp((g_reg[ks] + 1e-6f) / (gr + 1e-6f), 0.72f, 1.25f);
                const float sil_guard = std::clamp((gr - 0.06f) / 0.14f, 0.0f, 1.0f);
                const float sc        = 1.0f + sil_guard * (ratio - 1.0f);
                yr_out *= sc;
                yi_out *= sc;
            }

            // 2b. 2D isolated musical-noise sparkle suppression (weak blips > 900 Hz)
            if (do_spk && k >= 2 && k < freq_bins - 2 && freqs[ks] > 900.0f && gr < 0.45f) {
                const float nb  = 0.25f * (g_raw[ks - 2] + g_raw[ks - 1] + g_raw[ks + 1] + g_raw[ks + 2]);
                const float ref = std::max(nb, 0.85f * prev_gain[ks]);
                if (gr > ref + 0.10f && gr > 1.85f * (ref + 0.015f)) {
                    const float gc    = (1.0f - spk_damp) * gr + spk_damp * ref;
                    const float scale = std::clamp(gc / (gr + 1e-9f), 0.35f, 1.0f);
                    yr_out *= scale;
                    yi_out *= scale;
                }
            }

            // 3. Balanced vocal presence bell (1.2-6.8 kHz) + de-boom low-shelf + noisy-phase > 6.5 kHz de-fizz
            if (do_tilt) {
                const float db = pres_db * eq_pres[ks] - lo_db * eq_lo[ks] - defizz_db * hf_roll[ks];
                if (std::fabs(db) > 1e-4f) {
                    const float gain = std::exp(db * kLn10Div20);
                    yr_out *= gain;
                    yi_out *= gain;
                }
            }

            Y[2 * k]     = yr_out;
            Y[2 * k + 1] = yi_out;
            out_pow_sum += static_cast<double>(yr_out) * static_cast<double>(yr_out) +
                           static_cast<double>(yi_out) * static_cast<double>(yi_out);
        }

        // 4. Pause-gated warm pink room-air comfort floor (gated to noisy pauses; zero fuzz on active speech/clean)
        const float mean_pow = static_cast<float>(out_pow_sum / static_cast<double>(freq_bins));
        if (sp_env > 0.45f && mean_pow > speech_pow_ema * 0.12f) {
            speech_pow_ema = (speech_pow_ema <= 0.0f) ? mean_pow : (0.95f * speech_pow_ema + 0.05f * mean_pow);
        }
        const float pause_w        = std::clamp(1.0f - 1.5f * sp_env, 0.0f, 1.0f) * heavy;
        const float speech_mag_ref = std::sqrt(std::max(speech_pow_ema, 0.0f));
        const bool  do_air         = (use_floor && pause_w > 0.05f && speech_mag_ref > 0.0f);

        for (int k = 0; k < freq_bins; ++k) {
            const size_t ks = static_cast<size_t>(k);
            float yr_out = Y[2 * k];
            float yi_out = Y[2 * k + 1];
            if (do_air && air_shape[ks] > 0.0f) {
                const float target_air = speech_mag_ref * floor_lin * pause_w * air_shape[ks];
                const float cur_mag    = std::sqrt(yr_out * yr_out + yi_out * yi_out);
                const float deficit    = target_air - cur_mag;
                if (deficit > 0.0f) {
                    const float phi = (k == 0 || k == freq_bins - 1) ? 0.0f : next_angle();
                    yr_out += deficit * std::cos(phi);
                    yi_out += deficit * std::sin(phi);
                    Y[2 * k]     = yr_out;
                    Y[2 * k + 1] = yi_out;
                }
            }
            const float opow = yr_out * yr_out + yi_out * yi_out;
            prev_gain[ks]    = std::clamp(std::sqrt(opow) / mag_x[ks], 0.0f, 1.5f);
        }
    }
}

// Causal per-frame STFT adaptive attenuation-limit controller.
// Operates on exact 4-hop aligned (X_aligned, Y_out) using phase-invariant magnitude SNR so:
//   - Clean frames stay near-transparent dry passthrough (0% consonant loss)
//   - Far-field / moderate frames get a gentle 0.5..6.0 dB floor (preserves /f/, /t/, /s/)
//   - Sudden mid-sentence harsh fan/TV frames smoothly lock onto 6..9 dB within ~30 ms!
inline float apply_adaptive_stft_floor_frame(
    const float *                  X_aligned,
    float *                        Y_out,
    int                            freq_bins,
    int                            model_sr,
    int                            n_fft,
    const DpdfNetAdaptiveOptions & opt,
    float &                        snr_db_ema,
    bool &                         snr_init,
    bool *                         out_active = nullptr) {
    if (out_active) *out_active = false;
    if (!opt.enabled || !X_aligned || !Y_out || freq_bins < 5) return 0.0f;
    const float df_hz = static_cast<float>(model_sr) / static_cast<float>(n_fft);
    int k_lo = 1, k_hi = freq_bins - 1;
    const float f_max = std::min(4200.0f, static_cast<float>(model_sr) * 0.44f);
    for (int k = 0; k < freq_bins; ++k) {
        const float fk = static_cast<float>(k) * df_hz;
        if (fk < 100.0f) k_lo = k + 1;
        if (fk <= f_max) k_hi = k;
    }
    k_lo = std::clamp(k_lo, 0, freq_bins - 1);
    k_hi = std::clamp(k_hi, k_lo, freq_bins - 1);

    double sig_e = 0.0;
    double noi_e = 0.0;
    for (int k = k_lo; k <= k_hi; ++k) {
        const float xr = X_aligned[2 * k], xi = X_aligned[2 * k + 1];
        const float yr = Y_out[2 * k],     yi = Y_out[2 * k + 1];
        const float mx = std::sqrt(xr * xr + xi * xi);
        const float y2 = yr * yr + yi * yi;
        const float my = std::sqrt(y2);
        const float dm = std::max(0.0f, mx - my);
        sig_e += static_cast<double>(y2);
        noi_e += static_cast<double>(dm * dm);
    }

    const bool active_frame = (sig_e + noi_e > 1e-6);
    if (out_active) *out_active = active_frame;
    if (sig_e + noi_e > 1e-8) {
        const float snr_inst_db = std::clamp(
            static_cast<float>(10.0 * std::log10((sig_e + 1e-12) / (noi_e + 1e-12))),
            -10.0f, 35.0f);
        if (!snr_init) {
            snr_db_ema = snr_inst_db;
            snr_init   = true;
        } else {
            // Fast downward attack (~30 ms) when mid-sentence noise hits; smooth release (~120 ms) when noise ends.
            const float rate = (snr_inst_db < snr_db_ema) ? 0.30f : 0.08f;
            snr_db_ema += rate * (snr_inst_db - snr_db_ema);
        }
    }

    float attn_db = opt.moderate_attn_db;
    if (snr_db_ema >= opt.clean_snr_db) {
        attn_db = opt.clean_attn_db;
    } else if (snr_db_ema >= opt.moderate_snr_db) {
        const float t = (snr_db_ema - opt.moderate_snr_db) / std::max(0.5f, opt.clean_snr_db - opt.moderate_snr_db);
        attn_db = opt.moderate_attn_db + t * (opt.clean_attn_db - opt.moderate_attn_db);
    } else {
        const float t = std::clamp(snr_db_ema / std::max(0.5f, opt.moderate_snr_db), 0.0f, 1.0f);
        attn_db = opt.harsh_attn_db + t * (opt.moderate_attn_db - opt.harsh_attn_db);
    }

    const float alpha = std::clamp(std::pow(10.0f, -std::max(0.0f, attn_db) / 20.0f), 0.05f, 1.0f);
    const float one_m = 1.0f - alpha;
    const size_t F2 = static_cast<size_t>(freq_bins) * 2u;
    for (size_t i = 0; i < F2; ++i) {
        Y_out[i] = alpha * X_aligned[i] + one_m * Y_out[i];
    }
    return attn_db;
}

} // namespace

std::vector<float> DpdfNetModel::denoise(
    std::span<const float>        audio_mono,
    int                           sample_rate,
    float                         attn_limit_db,
    const DpdfNetNaturalOptions & natural_opts,
    DpdfNetStats *                stats) const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::denoise called before load()");
    if (audio_mono.empty()) return {};

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    DpdfNetStats st_out{};
    st_out.audio_s = static_cast<double>(audio_mono.size()) / static_cast<double>(sample_rate);

    const auto & cfg = impl_->cfg;
    const int n_fft  = cfg.n_fft;
    const int hop    = cfg.hop_length;
    const int F_bins = cfg.freq_bins;

    // 1. Resample to model SR only when needed (48 kHz HR preserves full 48 kHz natively!)
    std::vector<float> wav_model;
    if (sample_rate == cfg.sample_rate) {
        wav_model.assign(audio_mono.begin(), audio_mono.end());
    } else {
        wav_model = resample_sinc(audio_mono, sample_rate, cfg.sample_rate);
    }
    const auto t1 = Clock::now();
    st_out.resample_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. Vorbis STFT framing with full 2*n_fft flush tail (preserves the final 20ms without clipping!)
    //    and center=True reflect pad (win_len/2, win_len/2) matching official Ceva-IP/DPDFNet.
    const size_t n_padded_0 = wav_model.size() + static_cast<size_t>(2 * n_fft);
    std::vector<float> y(n_padded_0, 0.0f);
    std::memcpy(y.data(), wav_model.data(), wav_model.size() * sizeof(float));

    const int pad_c = n_fft / 2;
    std::vector<float> yc(n_padded_0 + static_cast<size_t>(2 * pad_c), 0.0f);
    for (int i = 0; i < pad_c; ++i) {
        const int src = std::min(static_cast<int>(n_padded_0) - 1, pad_c - i);
        yc[i] = y[src];
    }
    std::memcpy(yc.data() + pad_c, y.data(), n_padded_0 * sizeof(float));
    for (int i = 0; i < pad_c; ++i) {
        const int src = std::max(0, static_cast<int>(n_padded_0) - 2 - i);
        yc[pad_c + n_padded_0 + i] = y[src];
    }

    const int n_frames = static_cast<int>((yc.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1;
    st_out.n_frames = n_frames;

    auto state = make_state();
    std::vector<float> spec_in(static_cast<size_t>(n_frames) * F_bins * 2);
    std::vector<float> spec_out(static_cast<size_t>(n_frames) * F_bins * 2);

    const float * win = impl_->fft.win.data();
    for (int f = 0; f < n_frames; ++f) {
        const float * seg = yc.data() + static_cast<size_t>(f) * hop;
        for (int i = 0; i < n_fft; ++i) state->fft_win_in[i] = seg[i] * win[i];
        impl_->fft.rfft(state->fft_win_in.data(),
                        spec_in.data() + static_cast<size_t>(f) * F_bins * 2,
                        state->fft_scr_re.data(),
                        state->fft_scr_im.data());
    }
    const auto t2 = Clock::now();
    st_out.stft_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    // 3. Causal chunked neural enhancement
    process_spec_frames(spec_in.data(), n_frames, spec_out.data(), *state);

    // Optional physics-based Zero-Metallic Perceptual Naturalness Post-Filter (0 extra FFT/VRAM!)
    if (natural_opts.enabled) {
        apply_natural_stft_postfilter(
            spec_in.data(), spec_out.data(), n_frames, F_bins, cfg.sample_rate, n_fft, natural_opts);
    }

    // Optional attenuation limit blending in STFT domain (matches infer_dpdfnet_onnx.py 4-hop alignment)
    if (attn_limit_db >= 0.0f) {
        const float alpha = std::pow(10.0f, -attn_limit_db / 20.0f);
        const float one_m = 1.0f - alpha;
        constexpr int kOffset = 4;
        const size_t F2 = static_cast<size_t>(F_bins) * 2;
        for (int f = 0; f < n_frames; ++f) {
            float * eo = spec_out.data() + static_cast<size_t>(f) * F2;
            if (f >= kOffset) {
                const float * no = spec_in.data() + static_cast<size_t>(f - kOffset) * F2;
                for (size_t i = 0; i < F2; ++i) eo[i] = alpha * no[i] + one_m * eo[i];
            } else {
                for (size_t i = 0; i < F2; ++i) eo[i] *= one_m;
            }
        }
    }
    const auto t3 = Clock::now();
    st_out.infer_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // 4. Exact Vorbis overlap-add iSTFT (center=True -> strip pad_c from start/end, then advance 2*n_fft)
    const size_t ola_len = static_cast<size_t>(n_frames - 1) * hop + static_cast<size_t>(n_fft);
    std::vector<float> ola(ola_len, 0.0f);
    std::vector<float> wsq(ola_len, 0.0f);
    for (int f = 0; f < n_frames; ++f) {
        impl_->fft.irfft(spec_out.data() + static_cast<size_t>(f) * F_bins * 2,
                         state->fft_out_t.data(),
                         state->fft_full_re.data(),
                         state->fft_full_im.data(),
                         state->fft_scr_re.data(),
                         state->fft_scr_im.data());
        const size_t base = static_cast<size_t>(f) * hop;
        for (int i = 0; i < n_fft; ++i) {
            const float w = win[i];
            ola[base + i] += state->fft_out_t[i] * w;
            wsq[base + i] += w * w;
        }
    }

    // Extract centered signal [pad_c .. ola_len - pad_c) and apply 2*n_fft latency shift
    const size_t centered_len = ola_len > static_cast<size_t>(2 * pad_c) ? (ola_len - static_cast<size_t>(2 * pad_c)) : 0;
    std::vector<float> out_model(wav_model.size(), 0.0f);
    const size_t shift = static_cast<size_t>(2 * n_fft);
    for (size_t i = 0; i < wav_model.size(); ++i) {
        const size_t ci = i + shift;
        if (ci < centered_len) {
            const size_t oi = ci + static_cast<size_t>(pad_c);
            const float denom = wsq[oi];
            out_model[i] = denom > 1e-8f ? (ola[oi] / denom) : ola[oi];
        }
    }
    const auto t4 = Clock::now();
    st_out.istft_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

    std::vector<float> out;
    if (sample_rate == cfg.sample_rate) {
        out = std::move(out_model);
    } else {
        out = resample_sinc(out_model, cfg.sample_rate, sample_rate);
        out.resize(audio_mono.size(), 0.0f);
    }
    const auto t5 = Clock::now();
    st_out.resample_ms += std::chrono::duration<double, std::milli>(t5 - t4).count();
    st_out.total_ms = std::chrono::duration<double, std::milli>(t5 - t0).count();
    if (stats) *stats = st_out;
    return out;
}

std::vector<float> DpdfNetModel::denoise_adaptive(
    std::span<const float> audio_mono,
    int                    sample_rate,
    DpdfNetStats *         stats) const {
    return denoise_adaptive(audio_mono, sample_rate, DpdfNetAdaptiveOptions{}, default_natural_options(), stats);
}

std::vector<float> DpdfNetModel::denoise_adaptive(
    std::span<const float>         audio_mono,
    int                            sample_rate,
    const DpdfNetAdaptiveOptions & adaptive_opts,
    const DpdfNetNaturalOptions &  natural_opts,
    DpdfNetStats *                 stats) const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::denoise_adaptive called before load()");
    if (audio_mono.empty()) {
        if (stats) *stats = {};
        return {};
    }
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const auto & cfg = impl_->cfg;
    DpdfNetStats st_out{};
    st_out.audio_s = static_cast<double>(audio_mono.size()) / static_cast<double>(sample_rate);

    std::vector<float> wav_model;
    if (sample_rate == cfg.sample_rate) {
        wav_model.assign(audio_mono.begin(), audio_mono.end());
    } else {
        wav_model = resample_sinc(audio_mono, sample_rate, cfg.sample_rate);
    }
    const auto t1 = Clock::now();
    st_out.resample_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int n_fft  = cfg.n_fft;
    const int hop    = cfg.hop_length;
    const int F_bins = cfg.freq_bins;
    const int pad_c  = n_fft / 2;

    std::vector<float> yc(static_cast<size_t>(pad_c) + wav_model.size() + static_cast<size_t>(2 * n_fft + pad_c), 0.0f);
    std::memcpy(yc.data() + pad_c, wav_model.data(), wav_model.size() * sizeof(float));

    const int n_frames = static_cast<int>((yc.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1;
    st_out.n_frames = n_frames;

    auto state = make_state();
    std::vector<float> spec_in(static_cast<size_t>(n_frames) * F_bins * 2);
    std::vector<float> spec_out(static_cast<size_t>(n_frames) * F_bins * 2);

    const float * win = impl_->fft.win.data();
    for (int f = 0; f < n_frames; ++f) {
        const float * seg = yc.data() + static_cast<size_t>(f) * hop;
        for (int i = 0; i < n_fft; ++i) state->fft_win_in[i] = seg[i] * win[i];
        impl_->fft.rfft(state->fft_win_in.data(),
                        spec_in.data() + static_cast<size_t>(f) * F_bins * 2,
                        state->fft_scr_re.data(),
                        state->fft_scr_im.data());
    }
    const auto t2 = Clock::now();
    st_out.stft_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    process_spec_frames(spec_in.data(), n_frames, spec_out.data(), *state);

    if (natural_opts.enabled) {
        apply_natural_stft_postfilter(
            spec_in.data(), spec_out.data(), n_frames, F_bins, cfg.sample_rate, n_fft, natural_opts);
    }

    if (adaptive_opts.enabled) {
        constexpr int kOffset = 4;
        const size_t F2 = static_cast<size_t>(F_bins) * 2u;
        float snr_ema = 12.0f;
        bool  snr_init = false;
        double attn_sum = 0.0;
        int    active_cnt = 0;
        float  max_attn = 0.0f;
        for (int f = kOffset; f < n_frames; ++f) {
            bool active = false;
            const float applied = apply_adaptive_stft_floor_frame(
                spec_in.data()  + static_cast<size_t>(f - kOffset) * F2,
                spec_out.data() + static_cast<size_t>(f) * F2,
                F_bins, cfg.sample_rate, n_fft, adaptive_opts, snr_ema, snr_init, &active);
            if (active) {
                attn_sum += static_cast<double>(applied);
                ++active_cnt;
                if (applied > max_attn) max_attn = applied;
            }
        }
        st_out.mean_adaptive_attn_db = active_cnt > 0 ? static_cast<float>(attn_sum / static_cast<double>(active_cnt)) : 0.0f;
        st_out.max_adaptive_attn_db  = max_attn;
    }
    const auto t3 = Clock::now();
    st_out.infer_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    const size_t ola_len = static_cast<size_t>(n_frames - 1) * hop + static_cast<size_t>(n_fft);
    std::vector<float> ola(ola_len, 0.0f);
    std::vector<float> wsq(ola_len, 0.0f);
    for (int f = 0; f < n_frames; ++f) {
        impl_->fft.irfft(spec_out.data() + static_cast<size_t>(f) * F_bins * 2,
                         state->fft_out_t.data(),
                         state->fft_full_re.data(),
                         state->fft_full_im.data(),
                         state->fft_scr_re.data(),
                         state->fft_scr_im.data());
        const size_t base = static_cast<size_t>(f) * hop;
        for (int i = 0; i < n_fft; ++i) {
            const float w = win[i];
            ola[base + i] += state->fft_out_t[i] * w;
            wsq[base + i] += w * w;
        }
    }

    const size_t centered_len = ola_len > static_cast<size_t>(2 * pad_c) ? (ola_len - static_cast<size_t>(2 * pad_c)) : 0;
    std::vector<float> out_model(wav_model.size(), 0.0f);
    const size_t shift = static_cast<size_t>(2 * n_fft);
    for (size_t i = 0; i < wav_model.size(); ++i) {
        const size_t ci = i + shift;
        if (ci < centered_len) {
            const size_t oi = ci + static_cast<size_t>(pad_c);
            const float denom = wsq[oi];
            out_model[i] = denom > 1e-8f ? (ola[oi] / denom) : ola[oi];
        }
    }
    const auto t4 = Clock::now();
    st_out.istft_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

    std::vector<float> out;
    if (sample_rate == cfg.sample_rate) {
        out = std::move(out_model);
    } else {
        out = resample_sinc(out_model, cfg.sample_rate, sample_rate);
        out.resize(audio_mono.size(), 0.0f);
    }
    const auto t5 = Clock::now();
    st_out.resample_ms += std::chrono::duration<double, std::milli>(t5 - t4).count();
    st_out.total_ms = std::chrono::duration<double, std::milli>(t5 - t0).count();
    if (stats) *stats = st_out;
    return out;
}

std::vector<int16_t> DpdfNetModel::denoise_pcm16(
    std::span<const int16_t> pcm16,
    int                      sample_rate,
    float                    blend_strength,
    DpdfNetStats *           stats) const {
    if (pcm16.empty()) return {};
    std::vector<float> f_in(pcm16.size());
    for (size_t i = 0; i < pcm16.size(); ++i) f_in[i] = static_cast<float>(pcm16[i]) / 32768.0f;

    // Convert blend_strength (1.0 = full clean, 0.0 = bypass) cleanly into attn_limit_db:
    // alpha = 1 - blend_strength -> attn_limit_db = -20 * log10(alpha)
    float attn_db = -1.0f;
    if (blend_strength < 0.999f) {
        const float alpha = std::clamp(1.0f - blend_strength, 1e-4f, 1.0f);
        attn_db = -20.0f * std::log10(alpha);
    }
    auto clean = denoise(f_in, sample_rate, attn_db, stats);
    std::vector<int16_t> out(clean.size());
    for (size_t i = 0; i < clean.size(); ++i) {
        const float v = std::clamp(clean[i], -1.0f, 1.0f);
        out[i] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
    }
    return out;
}

void DpdfNetModel::stream_reset(State & st, int input_sample_rate) const {
    reset_state(st);
    st.stream_in_sr = input_sample_rate > 0 ? input_sample_rate : impl_->cfg.sample_rate;
}

void DpdfNetModel::stream_set_adaptive(State & st, bool enable, const DpdfNetAdaptiveOptions & opts) const {
    st.stream_adaptive_enabled = enable;
    st.stream_adaptive_opts    = opts;
    st.stream_adaptive_opts.enabled = enable;
}

bool DpdfNetModel::stream_adaptive_enabled(const State & st) const noexcept {
    return st.stream_adaptive_enabled && st.stream_adaptive_opts.enabled;
}

float DpdfNetModel::stream_mean_adaptive_attn_db(const State & st) const noexcept {
    if (st.stream_adapt_active_frames <= 0) return 0.0f;
    return static_cast<float>(st.stream_adapt_attn_sum_db / static_cast<double>(st.stream_adapt_active_frames));
}

float DpdfNetModel::stream_max_adaptive_attn_db(const State & st) const noexcept {
    return st.stream_adapt_max_attn_db;
}

void DpdfNetModel::stream_push_pcm16(std::span<const int16_t> pcm16, State & st) const {
    if (!is_loaded() || pcm16.empty()) return;
    const auto & cfg = impl_->cfg;
    const int n_fft  = cfg.n_fft;
    const int hop    = cfg.hop_length;
    const int F_bins = cfg.freq_bins;

    st.stream_chunk_f32.resize(pcm16.size());
    constexpr float kInv32768 = 1.0f / 32768.0f;
    for (size_t i = 0; i < pcm16.size(); ++i) st.stream_chunk_f32[i] = static_cast<float>(pcm16[i]) * kInv32768;
    st.stream_raw_in.insert(st.stream_raw_in.end(), st.stream_chunk_f32.begin(), st.stream_chunk_f32.end());

    if (!st.stream_started) {
        // Prepend half-window zeros (causal equivalent of center pad)
        st.stream_model_buf.assign(static_cast<size_t>(hop), 0.0f);
        st.stream_started = true;
    }
    if (st.stream_in_sr == cfg.sample_rate) {
        st.stream_model_buf.insert(st.stream_model_buf.end(), st.stream_chunk_f32.begin(), st.stream_chunk_f32.end());
    } else {
        auto chunk_m = resample_sinc(st.stream_chunk_f32, st.stream_in_sr, cfg.sample_rate);
        st.stream_model_buf.insert(st.stream_model_buf.end(), chunk_m.begin(), chunk_m.end());
    }

    // Process ready frames in batches of `chunk_frames` right during speech so EOS latency is tiny!
    const int avail_frames = st.stream_model_buf.size() >= static_cast<size_t>(n_fft)
        ? static_cast<int>((st.stream_model_buf.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1
        : 0;
    if (avail_frames <= 0) return;

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const size_t spec_floats = static_cast<size_t>(avail_frames) * F_bins * 2;
    if (st.stream_spec_in.size() < spec_floats) {
        st.stream_spec_in.resize(spec_floats);
        st.stream_spec_out.resize(spec_floats);
    }
    float * spec_in  = st.stream_spec_in.data();
    float * spec_out = st.stream_spec_out.data();
    const float * win = impl_->fft.win.data();
    for (int f = 0; f < avail_frames; ++f) {
        const float * seg = st.stream_model_buf.data() + static_cast<size_t>(f) * hop;
        for (int i = 0; i < n_fft; ++i) st.fft_win_in[i] = seg[i] * win[i];
        impl_->fft.rfft(st.fft_win_in.data(),
                        spec_in + static_cast<size_t>(f) * F_bins * 2,
                        st.fft_scr_re.data(), st.fft_scr_im.data());
    }
    process_spec_frames(spec_in, avail_frames, spec_out, st);

    // Optional causal per-frame adaptive STFT attenuation floor (exact 4-hop lookahead ring)
    if (st.stream_adaptive_enabled && st.stream_adaptive_opts.enabled) {
        const size_t F2 = static_cast<size_t>(F_bins) * 2u;
        if (st.stream_spec_in_ring.size() != 4u * F2) {
            st.stream_spec_in_ring.assign(4u * F2, 0.0f);
            st.stream_spec_ring_pos  = 0;
            st.stream_spec_ring_seen = 0;
        }
        for (int f = 0; f < avail_frames; ++f) {
            const float * x_cur = spec_in  + static_cast<size_t>(f) * F2;
            float *       y_cur = spec_out + static_cast<size_t>(f) * F2;
            if (st.stream_spec_ring_seen >= 4) {
                const float * x_del = st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2;
                bool active = false;
                const float applied = apply_adaptive_stft_floor_frame(
                    x_del, y_cur, F_bins, cfg.sample_rate, n_fft,
                    st.stream_adaptive_opts, st.stream_adapt_snr_db_ema, st.stream_adapt_snr_init, &active);
                if (active) {
                    st.stream_adapt_attn_sum_db += static_cast<double>(applied);
                    ++st.stream_adapt_active_frames;
                    if (applied > st.stream_adapt_max_attn_db) st.stream_adapt_max_attn_db = applied;
                }
            }
            std::memcpy(st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2,
                        x_cur, F2 * sizeof(float));
            st.stream_spec_ring_pos = (st.stream_spec_ring_pos + 1) & 3;
            ++st.stream_spec_ring_seen;
        }
    }

    // Exact Vorbis overlap-add (w[i]^2 + w[i+hop]^2 == 1.0!)
    for (int f = 0; f < avail_frames; ++f) {
        impl_->fft.irfft(spec_out + static_cast<size_t>(f) * F_bins * 2,
                         st.fft_out_t.data(),
                         st.fft_full_re.data(), st.fft_full_im.data(),
                         st.fft_scr_re.data(),  st.fft_scr_im.data());
        for (int i = 0; i < hop; ++i) {
            st.stream_out_model.push_back(st.stream_ola_tail[i] + st.fft_out_t[i] * win[i]);
            st.stream_ola_tail[i] = st.fft_out_t[hop + i] * win[hop + i];
        }
    }

    const size_t consumed = static_cast<size_t>(avail_frames) * hop;
    st.stream_model_buf.erase(st.stream_model_buf.begin(), st.stream_model_buf.begin() + static_cast<std::ptrdiff_t>(consumed));
    st.stream_frames_done += avail_frames;
    st.stream_infer_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<int16_t> DpdfNetModel::stream_finish_pcm16(
    State &        st,
    float          blend_strength,
    DpdfNetStats * stats) const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::stream_finish_pcm16 called before load()");
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const auto & cfg = impl_->cfg;
    const int n_fft  = cfg.n_fft;
    const int hop    = cfg.hop_length;
    const int F_bins = cfg.freq_bins;

    // Flush the 2*n_fft lookahead tail + remaining unframed samples
    const size_t flush_zeros = static_cast<size_t>(2 * n_fft + hop);
    if (!st.stream_started) {
        st.stream_model_buf.assign(static_cast<size_t>(hop), 0.0f);
        st.stream_started = true;
    }
    st.stream_model_buf.insert(st.stream_model_buf.end(), flush_zeros, 0.0f);

    const int tail_frames = st.stream_model_buf.size() >= static_cast<size_t>(n_fft)
        ? static_cast<int>((st.stream_model_buf.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1
        : 0;
    if (tail_frames > 0) {
        std::vector<float> spec_in(static_cast<size_t>(tail_frames) * F_bins * 2);
        std::vector<float> spec_out(static_cast<size_t>(tail_frames) * F_bins * 2);
        const float * win = impl_->fft.win.data();
        for (int f = 0; f < tail_frames; ++f) {
            const float * seg = st.stream_model_buf.data() + static_cast<size_t>(f) * hop;
            for (int i = 0; i < n_fft; ++i) st.fft_win_in[i] = seg[i] * win[i];
            impl_->fft.rfft(st.fft_win_in.data(),
                            spec_in.data() + static_cast<size_t>(f) * F_bins * 2,
                            st.fft_scr_re.data(), st.fft_scr_im.data());
        }
        process_spec_frames(spec_in.data(), tail_frames, spec_out.data(), st);
        if (st.stream_adaptive_enabled && st.stream_adaptive_opts.enabled) {
            const size_t F2 = static_cast<size_t>(F_bins) * 2u;
            for (int f = 0; f < tail_frames; ++f) {
                const float * x_cur = spec_in.data()  + static_cast<size_t>(f) * F2;
                float *       y_cur = spec_out.data() + static_cast<size_t>(f) * F2;
                if (st.stream_spec_ring_seen >= 4) {
                    const float * x_del = st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2;
                    bool active = false;
                    const float applied = apply_adaptive_stft_floor_frame(
                        x_del, y_cur, F_bins, cfg.sample_rate, n_fft,
                        st.stream_adaptive_opts, st.stream_adapt_snr_db_ema, st.stream_adapt_snr_init, &active);
                    if (active) {
                        st.stream_adapt_attn_sum_db += static_cast<double>(applied);
                        ++st.stream_adapt_active_frames;
                        if (applied > st.stream_adapt_max_attn_db) st.stream_adapt_max_attn_db = applied;
                    }
                }
                std::memcpy(st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2,
                            x_cur, F2 * sizeof(float));
                st.stream_spec_ring_pos = (st.stream_spec_ring_pos + 1) & 3;
                ++st.stream_spec_ring_seen;
            }
        }
        for (int f = 0; f < tail_frames; ++f) {
            impl_->fft.irfft(spec_out.data() + static_cast<size_t>(f) * F_bins * 2,
                             st.fft_out_t.data(),
                             st.fft_full_re.data(), st.fft_full_im.data(),
                             st.fft_scr_re.data(),  st.fft_scr_im.data());
            for (int i = 0; i < hop; ++i) {
                st.stream_out_model.push_back(st.stream_ola_tail[i] + st.fft_out_t[i] * win[i]);
                st.stream_ola_tail[i] = st.fft_out_t[hop + i] * win[hop + i];
            }
        }
        st.stream_frames_done += tail_frames;
    }

    // Align output: strip initial center hop + 2*n_fft lookahead latency
    const size_t shift = static_cast<size_t>(hop + 2 * n_fft);
    const size_t target_model_len = (st.stream_in_sr == cfg.sample_rate)
        ? st.stream_raw_in.size()
        : static_cast<size_t>(std::llround(static_cast<double>(st.stream_raw_in.size()) * cfg.sample_rate / st.stream_in_sr));
    std::vector<float> aligned(target_model_len, 0.0f);
    for (size_t i = 0; i < target_model_len; ++i) {
        if (i + shift < st.stream_out_model.size()) aligned[i] = st.stream_out_model[i + shift];
    }

    std::vector<float> clean = (st.stream_in_sr == cfg.sample_rate)
        ? std::move(aligned)
        : resample_sinc(aligned, cfg.sample_rate, st.stream_in_sr);
    clean.resize(st.stream_raw_in.size(), 0.0f);

    const float b = std::clamp(blend_strength, 0.0f, 1.0f);
    std::vector<int16_t> out(st.stream_raw_in.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const float mixed = b * clean[i] + (1.0f - b) * st.stream_raw_in[i];
        out[i] = static_cast<int16_t>(std::lrintf(std::clamp(mixed, -1.0f, 1.0f) * 32767.0f));
    }

    const double eos_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (stats) {
        stats->audio_s               = static_cast<double>(st.stream_raw_in.size()) / static_cast<double>(st.stream_in_sr);
        stats->n_frames              = st.stream_frames_done;
        stats->infer_ms              = st.stream_infer_ms + eos_ms;
        stats->total_ms              = eos_ms; // EOS tail latency!
        stats->mean_adaptive_attn_db = stream_mean_adaptive_attn_db(st);
        stats->max_adaptive_attn_db  = stream_max_adaptive_attn_db(st);
    }
    return out;
}

std::vector<float> DpdfNetModel::stream_push_and_pop_f32(
    std::span<const int16_t> pcm16,
    State &                  st,
    float                    blend_strength) const {
    if (!is_loaded() || pcm16.empty()) return {};
    stream_push_pcm16(pcm16, st);
    const auto & cfg = impl_->cfg;
    if (st.stream_in_sr != cfg.sample_rate) {
        // When resampling is required, emit full resampled output cleanly at finish().
        return {};
    }
    const size_t shift = static_cast<size_t>(cfg.hop_length + 2 * cfg.n_fft);
    const size_t ready_total = (st.stream_out_model.size() > shift)
        ? std::min(st.stream_raw_in.size(), st.stream_out_model.size() - shift)
        : 0;
    if (ready_total <= st.stream_popped_samples) return {};

    const float b = std::clamp(blend_strength, 0.0f, 1.0f);
    const float one_m_b = 1.0f - b;
    const size_t n_new = ready_total - st.stream_popped_samples;
    std::vector<float> out(n_new);
    for (size_t k = 0; k < n_new; ++k) {
        const size_t i = st.stream_popped_samples + k;
        out[k] = std::clamp(b * st.stream_out_model[i + shift] + one_m_b * st.stream_raw_in[i], -1.0f, 1.0f);
    }
    st.stream_popped_samples = ready_total;

    // Compact already-popped samples so 24/7 continuous streams (e.g., always-on wake denoise)
    // stay strictly bounded at <= ~136 KB instead of growing indefinitely!
    constexpr size_t kCompactThresh = 16384;
    if (st.stream_popped_samples >= kCompactThresh) {
        const size_t drop = st.stream_popped_samples;
        st.stream_raw_in.erase(st.stream_raw_in.begin(),
                               st.stream_raw_in.begin() + static_cast<std::ptrdiff_t>(drop));
        st.stream_out_model.erase(st.stream_out_model.begin(),
                                  st.stream_out_model.begin() + static_cast<std::ptrdiff_t>(drop));
        st.stream_popped_samples = 0;
    }
    return out;
}

std::vector<float> DpdfNetModel::stream_finish_pop_f32(
    State &        st,
    float          blend_strength,
    DpdfNetStats * stats) const {
    if (!is_loaded()) throw std::runtime_error("DpdfNetModel::stream_finish_pop_f32 called before load()");
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const auto & cfg = impl_->cfg;
    const int n_fft  = cfg.n_fft;
    const int hop    = cfg.hop_length;
    const int F_bins = cfg.freq_bins;

    const size_t flush_zeros = static_cast<size_t>(2 * n_fft + hop);
    if (!st.stream_started) {
        st.stream_model_buf.assign(static_cast<size_t>(hop), 0.0f);
        st.stream_started = true;
    }
    st.stream_model_buf.insert(st.stream_model_buf.end(), flush_zeros, 0.0f);

    const int tail_frames = st.stream_model_buf.size() >= static_cast<size_t>(n_fft)
        ? static_cast<int>((st.stream_model_buf.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1
        : 0;
    if (tail_frames > 0) {
        std::vector<float> spec_in(static_cast<size_t>(tail_frames) * F_bins * 2);
        std::vector<float> spec_out(static_cast<size_t>(tail_frames) * F_bins * 2);
        const float * win = impl_->fft.win.data();
        for (int f = 0; f < tail_frames; ++f) {
            const float * seg = st.stream_model_buf.data() + static_cast<size_t>(f) * hop;
            for (int i = 0; i < n_fft; ++i) st.fft_win_in[i] = seg[i] * win[i];
            impl_->fft.rfft(st.fft_win_in.data(),
                            spec_in.data() + static_cast<size_t>(f) * F_bins * 2,
                            st.fft_scr_re.data(), st.fft_scr_im.data());
        }
        process_spec_frames(spec_in.data(), tail_frames, spec_out.data(), st);
        if (st.stream_adaptive_enabled && st.stream_adaptive_opts.enabled) {
            const size_t F2 = static_cast<size_t>(F_bins) * 2u;
            for (int f = 0; f < tail_frames; ++f) {
                const float * x_cur = spec_in.data()  + static_cast<size_t>(f) * F2;
                float *       y_cur = spec_out.data() + static_cast<size_t>(f) * F2;
                if (st.stream_spec_ring_seen >= 4) {
                    const float * x_del = st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2;
                    bool active = false;
                    const float applied = apply_adaptive_stft_floor_frame(
                        x_del, y_cur, F_bins, cfg.sample_rate, n_fft,
                        st.stream_adaptive_opts, st.stream_adapt_snr_db_ema, st.stream_adapt_snr_init, &active);
                    if (active) {
                        st.stream_adapt_attn_sum_db += static_cast<double>(applied);
                        ++st.stream_adapt_active_frames;
                        if (applied > st.stream_adapt_max_attn_db) st.stream_adapt_max_attn_db = applied;
                    }
                }
                std::memcpy(st.stream_spec_in_ring.data() + static_cast<size_t>(st.stream_spec_ring_pos) * F2,
                            x_cur, F2 * sizeof(float));
                st.stream_spec_ring_pos = (st.stream_spec_ring_pos + 1) & 3;
                ++st.stream_spec_ring_seen;
            }
        }
        for (int f = 0; f < tail_frames; ++f) {
            impl_->fft.irfft(spec_out.data() + static_cast<size_t>(f) * F_bins * 2,
                             st.fft_out_t.data(),
                             st.fft_full_re.data(), st.fft_full_im.data(),
                             st.fft_scr_re.data(),  st.fft_scr_im.data());
            for (int i = 0; i < hop; ++i) {
                st.stream_out_model.push_back(st.stream_ola_tail[i] + st.fft_out_t[i] * win[i]);
                st.stream_ola_tail[i] = st.fft_out_t[hop + i] * win[hop + i];
            }
        }
        st.stream_frames_done += tail_frames;
    }

    const size_t shift = static_cast<size_t>(hop + 2 * n_fft);
    const float b = std::clamp(blend_strength, 0.0f, 1.0f);
    const float one_m_b = 1.0f - b;
    std::vector<float> out;

    if (st.stream_in_sr == cfg.sample_rate) {
        const size_t rem = st.stream_raw_in.size() > st.stream_popped_samples
            ? (st.stream_raw_in.size() - st.stream_popped_samples)
            : 0;
        out.resize(rem, 0.0f);
        for (size_t k = 0; k < rem; ++k) {
            const size_t i = st.stream_popped_samples + k;
            const float c = (i + shift < st.stream_out_model.size()) ? st.stream_out_model[i + shift] : 0.0f;
            out[k] = std::clamp(b * c + one_m_b * st.stream_raw_in[i], -1.0f, 1.0f);
        }
        st.stream_popped_samples = st.stream_raw_in.size();
    } else {
        const size_t target_model_len = static_cast<size_t>(std::llround(
            static_cast<double>(st.stream_raw_in.size()) * cfg.sample_rate / st.stream_in_sr));
        std::vector<float> aligned(target_model_len, 0.0f);
        for (size_t i = 0; i < target_model_len; ++i) {
            if (i + shift < st.stream_out_model.size()) aligned[i] = st.stream_out_model[i + shift];
        }
        auto clean = resample_sinc(aligned, cfg.sample_rate, st.stream_in_sr);
        clean.resize(st.stream_raw_in.size(), 0.0f);
        out.resize(st.stream_raw_in.size());
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = std::clamp(b * clean[i] + one_m_b * st.stream_raw_in[i], -1.0f, 1.0f);
        }
        st.stream_popped_samples = st.stream_raw_in.size();
    }

    const double eos_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (stats) {
        stats->audio_s               = static_cast<double>(st.stream_raw_in.size()) / static_cast<double>(st.stream_in_sr);
        stats->n_frames              = st.stream_frames_done;
        stats->infer_ms              = st.stream_infer_ms + eos_ms;
        stats->total_ms              = eos_ms;
        stats->mean_adaptive_attn_db = stream_mean_adaptive_attn_db(st);
        stats->max_adaptive_attn_db  = stream_max_adaptive_attn_db(st);
    }
    return out;
}

} // namespace llama_voice
