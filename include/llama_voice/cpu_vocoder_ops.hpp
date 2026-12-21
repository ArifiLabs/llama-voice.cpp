#pragma once

#include "ggml.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {
namespace cpu_vocoder {

// Kill-switch: GGML_ARIFI_CPU_SNAKE_FUSED=0 falls back to standard 5-op ggml Snake graph on CPU.
inline bool cpu_snake_fused_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_ARIFI_CPU_SNAKE_FUSED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

// Compute y = x + inv_beta * sin(alpha * x)^2 over one contiguous row [L] for channel c.
// Uses period-pi identity sin(r + q*pi)^2 == sin(r)^2 (zero quadrant branching) with
// 3-term Cody-Waite reduction and degree-11 polynomial (< 1 ULP FP32 accuracy across |alpha*x| <= 25000).
inline void snake1d_row_f32(float * dst, const float * src, int64_t L, float alpha, float inv_beta) noexcept {
    constexpr float kInvPi = 0.31830988618379067154f;
    // 11-bit mantissa splits so q * kPi1 and q * kPi2 stay exact up to |q| <= 8192 (|ax| <= 25735).
    constexpr float kPi1   = 3.140625f;
    constexpr float kPi2   = 0.0009670257568359375f;
    constexpr float kPi3   = 6.2783294652035693e-7f;
    constexpr float kC3    = -1.6666666666666666e-1f;
    constexpr float kC5    =  8.3333333333333332e-3f;
    constexpr float kC7    = -1.9841269841269841e-4f;
    constexpr float kC9    =  2.7557319223985893e-6f;
    constexpr float kC11   = -2.5052108385441720e-8f;

    int64_t i = 0;

#if defined(__AVX512F__)
    const __m512 v_alpha  = _mm512_set1_ps(alpha);
    const __m512 v_inv_b  = _mm512_set1_ps(inv_beta);
    const __m512 v_inv_pi = _mm512_set1_ps(kInvPi);
    const __m512 v_pi1    = _mm512_set1_ps(kPi1);
    const __m512 v_pi2    = _mm512_set1_ps(kPi2);
    const __m512 v_pi3    = _mm512_set1_ps(kPi3);
    const __m512 v_c3     = _mm512_set1_ps(kC3);
    const __m512 v_c5     = _mm512_set1_ps(kC5);
    const __m512 v_c7     = _mm512_set1_ps(kC7);
    const __m512 v_c9     = _mm512_set1_ps(kC9);
    const __m512 v_c11    = _mm512_set1_ps(kC11);
    const __m512 v_one    = _mm512_set1_ps(1.0f);

    for (; i + 16 <= L; i += 16) {
        const __m512 x  = _mm512_loadu_ps(src + i);
        const __m512 ax = _mm512_mul_ps(x, v_alpha);
        const __m512 q  = _mm512_roundscale_ps(_mm512_mul_ps(ax, v_inv_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(q, v_pi1, ax);
        r = _mm512_fnmadd_ps(q, v_pi2, r);
        r = _mm512_fnmadd_ps(q, v_pi3, r);
        const __m512 r2 = _mm512_mul_ps(r, r);
        __m512 p = _mm512_fmadd_ps(r2, v_c11, v_c9);
        p = _mm512_fmadd_ps(r2, p, v_c7);
        p = _mm512_fmadd_ps(r2, p, v_c5);
        p = _mm512_fmadd_ps(r2, p, v_c3);
        p = _mm512_fmadd_ps(r2, p, v_one);
        const __m512 s  = _mm512_mul_ps(r, p);
        const __m512 s2 = _mm512_mul_ps(s, s);
        const __m512 y  = _mm512_fmadd_ps(s2, v_inv_b, x);
        _mm512_storeu_ps(dst + i, y);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 v_alpha  = _mm256_set1_ps(alpha);
    const __m256 v_inv_b  = _mm256_set1_ps(inv_beta);
    const __m256 v_inv_pi = _mm256_set1_ps(kInvPi);
    const __m256 v_pi1    = _mm256_set1_ps(kPi1);
    const __m256 v_pi2    = _mm256_set1_ps(kPi2);
    const __m256 v_pi3    = _mm256_set1_ps(kPi3);
    const __m256 v_c3     = _mm256_set1_ps(kC3);
    const __m256 v_c5     = _mm256_set1_ps(kC5);
    const __m256 v_c7     = _mm256_set1_ps(kC7);
    const __m256 v_c9     = _mm256_set1_ps(kC9);
    const __m256 v_c11    = _mm256_set1_ps(kC11);
    const __m256 v_one    = _mm256_set1_ps(1.0f);

    for (; i + 8 <= L; i += 8) {
        const __m256 x  = _mm256_loadu_ps(src + i);
        const __m256 ax = _mm256_mul_ps(x, v_alpha);
        const __m256 q  = _mm256_round_ps(_mm256_mul_ps(ax, v_inv_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(q, v_pi1, ax);
        r = _mm256_fnmadd_ps(q, v_pi2, r);
        r = _mm256_fnmadd_ps(q, v_pi3, r);
        const __m256 r2 = _mm256_mul_ps(r, r);
        __m256 p = _mm256_fmadd_ps(r2, v_c11, v_c9);
        p = _mm256_fmadd_ps(r2, p, v_c7);
        p = _mm256_fmadd_ps(r2, p, v_c5);
        p = _mm256_fmadd_ps(r2, p, v_c3);
        p = _mm256_fmadd_ps(r2, p, v_one);
        const __m256 s  = _mm256_mul_ps(r, p);
        const __m256 s2 = _mm256_mul_ps(s, s);
        const __m256 y  = _mm256_fmadd_ps(s2, v_inv_b, x);
        _mm256_storeu_ps(dst + i, y);
    }
#elif defined(__ARM_NEON)
    const float32x4_t v_alpha  = vdupq_n_f32(alpha);
    const float32x4_t v_inv_b  = vdupq_n_f32(inv_beta);
    const float32x4_t v_inv_pi = vdupq_n_f32(kInvPi);
    const float32x4_t v_pi1    = vdupq_n_f32(kPi1);
    const float32x4_t v_pi2    = vdupq_n_f32(kPi2);
    const float32x4_t v_pi3    = vdupq_n_f32(kPi3);
    const float32x4_t v_c3     = vdupq_n_f32(kC3);
    const float32x4_t v_c5     = vdupq_n_f32(kC5);
    const float32x4_t v_c7     = vdupq_n_f32(kC7);
    const float32x4_t v_c9     = vdupq_n_f32(kC9);
    const float32x4_t v_c11    = vdupq_n_f32(kC11);
    const float32x4_t v_one    = vdupq_n_f32(1.0f);

    for (; i + 4 <= L; i += 4) {
        const float32x4_t x  = vld1q_f32(src + i);
        const float32x4_t ax = vmulq_f32(x, v_alpha);
        const float32x4_t q  = vrndnq_f32(vmulq_f32(ax, v_inv_pi));
        float32x4_t r = vmlsq_f32(ax, q, v_pi1);
        r = vmlsq_f32(r, q, v_pi2);
        r = vmlsq_f32(r, q, v_pi3);
        const float32x4_t r2 = vmulq_f32(r, r);
        float32x4_t p = vmlaq_f32(v_c9, r2, v_c11);
        p = vmlaq_f32(v_c7, r2, p);
        p = vmlaq_f32(v_c5, r2, p);
        p = vmlaq_f32(v_c3, r2, p);
        p = vmlaq_f32(v_one, r2, p);
        const float32x4_t s  = vmulq_f32(r, p);
        const float32x4_t s2 = vmulq_f32(s, s);
        const float32x4_t y  = vmlaq_f32(x, s2, v_inv_b);
        vst1q_f32(dst + i, y);
    }
#endif

    for (; i < L; ++i) {
        const float x = src[i];
        const float s = std::sin(x * alpha);
        dst[i] = x + inv_beta * s * s;
    }
}

// Multi-threaded ggml custom3 op for Snake1D on [L, C] F32 tensors:
// a = x [L, C], b = alpha [1, C] or [C], c = inv_beta [1, C] or [C].
inline void ggml_snake1d_cpu_op(
    struct ggml_tensor *       dst,
    const struct ggml_tensor * a,
    const struct ggml_tensor * b,
    const struct ggml_tensor * c,
    int                        ith,
    int                        nth,
    void *                     /*userdata*/) {
    const int64_t L  = a->ne[0];
    const int64_t C  = a->ne[1];
    const int64_t B2 = a->ne[2];
    const int64_t B3 = a->ne[3];
    const int64_t total_rows = C * B2 * B3;
    if (total_rows <= 0 || L <= 0) return;

    const float * alpha_ptr = static_cast<const float *>(b->data);
    const float * invb_ptr  = static_cast<const float *>(c->data);
    const size_t  alpha_nb  = (b->ne[1] == C) ? b->nb[1] : b->nb[0];
    const size_t  invb_nb   = (c->ne[1] == C) ? c->nb[1] : c->nb[0];

    const char * src_base = static_cast<const char *>(a->data);
    char *       dst_base = static_cast<char *>(dst->data);

    // Parallelize across rows when rows >= nth; otherwise split along L within each row
    if (total_rows >= nth) {
        const int64_t r_per = (total_rows + nth - 1) / nth;
        const int64_t r0    = static_cast<int64_t>(ith) * r_per;
        const int64_t r1    = (r0 + r_per < total_rows) ? (r0 + r_per) : total_rows;
        for (int64_t row = r0; row < r1; ++row) {
            const int64_t ch = row % C;
            const int64_t rem = row / C;
            const int64_t i2 = rem % B2;
            const int64_t i3 = rem / B2;
            const float * sp = reinterpret_cast<const float *>(
                src_base + ch * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
            float * dp = reinterpret_cast<float *>(
                dst_base + ch * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            const float al = *reinterpret_cast<const float *>(reinterpret_cast<const char *>(alpha_ptr) + ch * alpha_nb);
            const float ib = *reinterpret_cast<const float *>(reinterpret_cast<const char *>(invb_ptr)  + ch * invb_nb);
            snake1d_row_f32(dp, sp, L, al, ib);
        }
    } else {
        const int64_t l_per = (L + nth - 1) / nth;
        const int64_t l0    = static_cast<int64_t>(ith) * l_per;
        const int64_t l1    = (l0 + l_per < L) ? (l0 + l_per) : L;
        if (l0 >= l1) return;
        for (int64_t row = 0; row < total_rows; ++row) {
            const int64_t ch = row % C;
            const int64_t rem = row / C;
            const int64_t i2 = rem % B2;
            const int64_t i3 = rem / B2;
            const float * sp = reinterpret_cast<const float *>(
                src_base + ch * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
            float * dp = reinterpret_cast<float *>(
                dst_base + ch * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            const float al = *reinterpret_cast<const float *>(reinterpret_cast<const char *>(alpha_ptr) + ch * alpha_nb);
            const float ib = *reinterpret_cast<const float *>(reinterpret_cast<const char *>(invb_ptr)  + ch * invb_nb);
            snake1d_row_f32(dp + l0, sp + l0, l1 - l0, al, ib);
        }
    }
}

// Helper for CPU vocoders (HiggsDAC, BigVGAN, Kokoro): uses single-pass multi-threaded SIMD Snake1D
// on CPU (eliminating 4 intermediate [L, C] passes and scalar sinf()), while leaving GPU paths untouched.
inline ggml_tensor * apply_snake_lc_maybe_cpu_fused(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  alpha,
    ggml_tensor *  inv_beta,
    bool           is_gpu) {
    if (!is_gpu && cpu_snake_fused_enabled() &&
        x_lc->type == GGML_TYPE_F32 &&
        alpha->type == GGML_TYPE_F32 &&
        inv_beta->type == GGML_TYPE_F32 &&
        ggml_is_contiguous_rows(x_lc)) {
        return ggml_map_custom3(ctx, x_lc, alpha, inv_beta, ggml_snake1d_cpu_op, GGML_N_TASKS_MAX, nullptr);
    }
    ggml_tensor * ax = ggml_mul(ctx, x_lc, alpha);
    ggml_tensor * s2 = ggml_sqr(ctx, ggml_sin(ctx, ax));
    return ggml_add(ctx, x_lc, ggml_mul(ctx, s2, inv_beta));
}

} // namespace cpu_vocoder
} // namespace llama_voice
