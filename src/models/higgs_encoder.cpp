#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/text_normalizer.hpp"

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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Modified Bessel function of the first kind, order 0 (for Kaiser window)
double bessel_i0(double x) {
    double sum  = 1.0;
    double term = 1.0;
    const double y = (x * 0.5) * (x * 0.5);
    for (int k = 1; k <= 32; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

struct SnakeWeights {
    ggml_tensor * alpha     = nullptr; // [1, C]
    ggml_tensor * inv_alpha = nullptr; // [1, C]
};

struct AcResUnitWeights {
    SnakeWeights  snake1;
    ggml_tensor * conv1_w = nullptr; // [7, C, C]
    ggml_tensor * conv1_b = nullptr; // [C]
    SnakeWeights  snake2;
    ggml_tensor * conv2_w = nullptr; // [C, C]
    ggml_tensor * conv2_b = nullptr; // [C]
};

struct AcBlockWeights {
    std::array<AcResUnitWeights, 3> res;
    SnakeWeights                    snake1;
    ggml_tensor *                   conv1_w = nullptr; // [K, C, 2C]
    ggml_tensor *                   conv1_b = nullptr; // [2C]
};

struct HubertLayerWeights {
    ggml_tensor * attn_q_w  = nullptr;
    ggml_tensor * attn_q_b  = nullptr;
    ggml_tensor * attn_k_w  = nullptr;
    ggml_tensor * attn_k_b  = nullptr;
    ggml_tensor * attn_v_w  = nullptr;
    ggml_tensor * attn_v_b  = nullptr;
    ggml_tensor * attn_o_w  = nullptr;
    ggml_tensor * attn_o_b  = nullptr;
    ggml_tensor * attn_ln_w = nullptr;
    ggml_tensor * attn_ln_b = nullptr;
    ggml_tensor * ffn_up_w  = nullptr;
    ggml_tensor * ffn_up_b  = nullptr;
    ggml_tensor * ffn_dn_w  = nullptr;
    ggml_tensor * ffn_dn_b  = nullptr;
    ggml_tensor * ffn_ln_w  = nullptr;
    ggml_tensor * ffn_ln_b  = nullptr;
};

struct SemResUnitWeights {
    ggml_tensor * conv1_w = nullptr; // [3, 768, 768]
    ggml_tensor * conv2_w = nullptr; // [768, 768]
};

struct SemBlockWeights {
    std::array<SemResUnitWeights, 2> res;
    ggml_tensor *                    conv_w = nullptr; // [3, 768, 768]
    ggml_tensor *                    conv_b = nullptr; // [768]
};

struct RvqStageHost {
    std::vector<float> proj_in_w;  // [64, 1024] row-major
    std::vector<float> proj_in_b;  // [64]
    std::vector<float> proj_out_w; // [1024, 64] row-major
    std::vector<float> proj_out_b; // [1024]
    std::vector<float> embed;      // [1024, 64] row-major
    std::vector<float> embed_norm2;// [1024]
};

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) {
        *err = "Missing HiggsEncoder GGUF tensor: " + name;
    }
    return t;
}

uint32_t get_u32_kv(gguf_context * gctx, const char * key, uint32_t def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_u32(gctx, id);
}

float get_f32_kv(gguf_context * gctx, const char * key, float def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    return gguf_get_val_f32(gctx, id);
}

std::vector<uint32_t> get_u32_arr(gguf_context * gctx, const char * key, std::vector<uint32_t> def) {
    const int64_t id = gguf_find_key(gctx, key);
    if (id < 0) return def;
    const size_t n = gguf_get_arr_n(gctx, id);
    const gguf_type arr_t = gguf_get_arr_type(gctx, id);
    const void * ptr = gguf_get_arr_data(gctx, id);
    std::vector<uint32_t> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (arr_t == GGUF_TYPE_UINT32)      out.push_back(static_cast<const uint32_t *>(ptr)[i]);
        else if (arr_t == GGUF_TYPE_INT32)  out.push_back(static_cast<uint32_t>(static_cast<const int32_t *>(ptr)[i]));
        else if (arr_t == GGUF_TYPE_INT64)  out.push_back(static_cast<uint32_t>(static_cast<const int64_t *>(ptr)[i]));
        else if (arr_t == GGUF_TYPE_UINT64) out.push_back(static_cast<uint32_t>(static_cast<const uint64_t *>(ptr)[i]));
    }
    return out;
}

// Snake1D on [L, C] with [1, C] leaves (fuses into single Vulkan SNAKE MUL shader)
ggml_tensor * apply_snake_lc(ggml_context * ctx, ggml_tensor * x, const SnakeWeights & s) {
    ggml_tensor * ax = ggml_mul(ctx, x, s.alpha);
    ggml_tensor * s2 = ggml_sqr(ctx, ggml_sin(ctx, ax));
    return ggml_add(ctx, x, ggml_mul(ctx, s2, s.inv_alpha));
}

// 1D Convolution on x [L, IC] with w [K, IC, OC], optional bias [OC], returning [OC, L_out]
ggml_tensor * conv1d_lc_to_cl(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            stride,
    int            pad,
    int            dilation) {
    const int64_t L  = x_lc->ne[0];
    const int64_t K  = w->ne[0];
    const int64_t IC = w->ne[1];
    const int64_t OC = w->ne[2];
    const ggml_type im_type = (w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_lc, L, IC, 1);
    ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, stride, 0, pad, 0, dilation, 0, false, im_type); // [K*IC, L_out, 1]
    const int64_t L_out  = im2col->ne[1];
    ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
    ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, L_out);
    ggml_tensor * y_cl   = ggml_mul_mat(ctx, w_2d, im_2d); // [OC, L_out]
    if (b) {
        y_cl = ggml_add(ctx, y_cl, ggml_reshape_2d(ctx, b, OC, 1));
    }
    return y_cl;
}

// 1D Convolution on x [L, IC] with w [K, IC, OC], optional bias [OC], returning [L_out, OC] directly (zero post-GEMM transpose!)
ggml_tensor * conv1d_lc_to_lc(
    ggml_context * ctx,
    ggml_tensor *  x_lc,
    ggml_tensor *  w,
    ggml_tensor *  b,
    int            stride,
    int            pad,
    int            dilation) {
    const int64_t L  = x_lc->ne[0];
    const int64_t K  = w->ne[0];
    const int64_t IC = w->ne[1];
    const int64_t OC = w->ne[2];
    const ggml_type im_type = (w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * x_3d   = ggml_reshape_3d(ctx, x_lc, L, IC, 1);
    ggml_tensor * im2col = ggml_im2col(ctx, w, x_3d, stride, 0, pad, 0, dilation, 0, false, im_type); // [K*IC, L_out, 1]
    const int64_t L_out  = im2col->ne[1];
    ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w, K * IC, OC);
    ggml_tensor * im_2d  = ggml_reshape_2d(ctx, im2col, K * IC, L_out);
    ggml_tensor * y_lc   = ggml_mul_mat(ctx, im_2d, w_2d); // [L_out, OC] directly!
    if (b) {
        y_lc = ggml_add(ctx, y_lc, ggml_reshape_2d(ctx, b, 1, OC));
    }
    return y_lc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
bool enc_has_avx512f_fma() noexcept {
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
    return ok;
}

bool enc_has_avx2_fma() noexcept {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

// Compute Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias optional, K multiple of 16)
// Loops N outer (4 rows at a time, kept in L1D!) so large W matrices (e.g. 4 MiB fc_w) are read ONCE!
__attribute__((target("avx512f,fma")))
void gemm_nt_avx512(
    const float * __restrict X,
    const float * __restrict W,
    const float * __restrict bias,
    float * __restrict Y,
    int M, int N, int K) noexcept {

    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const float * w0 = W + static_cast<size_t>(n + 0) * K;
        const float * w1 = W + static_cast<size_t>(n + 1) * K;
        const float * w2 = W + static_cast<size_t>(n + 2) * K;
        const float * w3 = W + static_cast<size_t>(n + 3) * K;
        const float b0 = bias ? bias[n + 0] : 0.0f;
        const float b1 = bias ? bias[n + 1] : 0.0f;
        const float b2 = bias ? bias[n + 2] : 0.0f;
        const float b3 = bias ? bias[n + 3] : 0.0f;

        int m = 0;
        for (; m + 4 <= M; m += 4) {
            const float * x0 = X + static_cast<size_t>(m + 0) * K;
            const float * x1 = X + static_cast<size_t>(m + 1) * K;
            const float * x2 = X + static_cast<size_t>(m + 2) * K;
            const float * x3 = X + static_cast<size_t>(m + 3) * K;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                const __m512 vw0 = _mm512_loadu_ps(w0 + k);
                const __m512 vw1 = _mm512_loadu_ps(w1 + k);
                const __m512 vw2 = _mm512_loadu_ps(w2 + k);
                const __m512 vw3 = _mm512_loadu_ps(w3 + k);
                const __m512 vx0 = _mm512_loadu_ps(x0 + k);
                c00 = _mm512_fmadd_ps(vx0, vw0, c00); c01 = _mm512_fmadd_ps(vx0, vw1, c01);
                c02 = _mm512_fmadd_ps(vx0, vw2, c02); c03 = _mm512_fmadd_ps(vx0, vw3, c03);
                const __m512 vx1 = _mm512_loadu_ps(x1 + k);
                c10 = _mm512_fmadd_ps(vx1, vw0, c10); c11 = _mm512_fmadd_ps(vx1, vw1, c11);
                c12 = _mm512_fmadd_ps(vx1, vw2, c12); c13 = _mm512_fmadd_ps(vx1, vw3, c13);
                const __m512 vx2 = _mm512_loadu_ps(x2 + k);
                c20 = _mm512_fmadd_ps(vx2, vw0, c20); c21 = _mm512_fmadd_ps(vx2, vw1, c21);
                c22 = _mm512_fmadd_ps(vx2, vw2, c22); c23 = _mm512_fmadd_ps(vx2, vw3, c23);
                const __m512 vx3 = _mm512_loadu_ps(x3 + k);
                c30 = _mm512_fmadd_ps(vx3, vw0, c30); c31 = _mm512_fmadd_ps(vx3, vw1, c31);
                c32 = _mm512_fmadd_ps(vx3, vw2, c32); c33 = _mm512_fmadd_ps(vx3, vw3, c33);
            }
            float s00 = _mm512_reduce_add_ps(c00) + b0, s01 = _mm512_reduce_add_ps(c01) + b1, s02 = _mm512_reduce_add_ps(c02) + b2, s03 = _mm512_reduce_add_ps(c03) + b3;
            float s10 = _mm512_reduce_add_ps(c10) + b0, s11 = _mm512_reduce_add_ps(c11) + b1, s12 = _mm512_reduce_add_ps(c12) + b2, s13 = _mm512_reduce_add_ps(c13) + b3;
            float s20 = _mm512_reduce_add_ps(c20) + b0, s21 = _mm512_reduce_add_ps(c21) + b1, s22 = _mm512_reduce_add_ps(c22) + b2, s23 = _mm512_reduce_add_ps(c23) + b3;
            float s30 = _mm512_reduce_add_ps(c30) + b0, s31 = _mm512_reduce_add_ps(c31) + b1, s32 = _mm512_reduce_add_ps(c32) + b2, s33 = _mm512_reduce_add_ps(c33) + b3;
            for (; k < K; ++k) {
                s00 += x0[k]*w0[k]; s01 += x0[k]*w1[k]; s02 += x0[k]*w2[k]; s03 += x0[k]*w3[k];
                s10 += x1[k]*w0[k]; s11 += x1[k]*w1[k]; s12 += x1[k]*w2[k]; s13 += x1[k]*w3[k];
                s20 += x2[k]*w0[k]; s21 += x2[k]*w1[k]; s22 += x2[k]*w2[k]; s23 += x2[k]*w3[k];
                s30 += x3[k]*w0[k]; s31 += x3[k]*w1[k]; s32 += x3[k]*w2[k]; s33 += x3[k]*w3[k];
            }
            float * y0 = Y + static_cast<size_t>(m + 0) * N + n;
            float * y1 = Y + static_cast<size_t>(m + 1) * N + n;
            float * y2 = Y + static_cast<size_t>(m + 2) * N + n;
            float * y3 = Y + static_cast<size_t>(m + 3) * N + n;
            y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
            y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
            y2[0] = s20; y2[1] = s21; y2[2] = s22; y2[3] = s23;
            y3[0] = s30; y3[1] = s31; y3[2] = s32; y3[3] = s33;
        }
        for (; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                const __m512 vx = _mm512_loadu_ps(x0 + k);
                c0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0 + k), c0);
                c1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1 + k), c1);
                c2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w2 + k), c2);
                c3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w3 + k), c3);
            }
            float s0 = _mm512_reduce_add_ps(c0) + b0, s1 = _mm512_reduce_add_ps(c1) + b1;
            float s2 = _mm512_reduce_add_ps(c2) + b2, s3 = _mm512_reduce_add_ps(c3) + b3;
            for (; k < K; ++k) { s0 += x0[k]*w0[k]; s1 += x0[k]*w1[k]; s2 += x0[k]*w2[k]; s3 += x0[k]*w3[k]; }
            float * y0 = Y + static_cast<size_t>(m) * N + n;
            y0[0] = s0; y0[1] = s1; y0[2] = s2; y0[3] = s3;
        }
    }
    for (; n < N; ++n) {
        const float * w0 = W + static_cast<size_t>(n) * K;
        const float b0 = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            __m512 c0 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) c0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), _mm512_loadu_ps(w0 + k), c0);
            float s0 = _mm512_reduce_add_ps(c0) + b0;
            for (; k < K; ++k) s0 += x0[k] * w0[k];
            Y[static_cast<size_t>(m) * N + n] = s0;
        }
    }
}

__attribute__((target("avx2,fma")))
inline float enc_hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

__attribute__((target("avx2,fma")))
void gemm_nt_avx2(
    const float * __restrict X,
    const float * __restrict W,
    const float * __restrict bias,
    float * __restrict Y,
    int M, int N, int K) noexcept {

    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const float * w0 = W + static_cast<size_t>(n + 0) * K;
        const float * w1 = W + static_cast<size_t>(n + 1) * K;
        const float * w2 = W + static_cast<size_t>(n + 2) * K;
        const float * w3 = W + static_cast<size_t>(n + 3) * K;
        const float b0 = bias ? bias[n + 0] : 0.0f;
        const float b1 = bias ? bias[n + 1] : 0.0f;
        const float b2 = bias ? bias[n + 2] : 0.0f;
        const float b3 = bias ? bias[n + 3] : 0.0f;

        int m = 0;
        for (; m + 2 <= M; m += 2) {
            const float * x0 = X + static_cast<size_t>(m + 0) * K;
            const float * x1 = X + static_cast<size_t>(m + 1) * K;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vw0 = _mm256_loadu_ps(w0 + k);
                const __m256 vw1 = _mm256_loadu_ps(w1 + k);
                const __m256 vw2 = _mm256_loadu_ps(w2 + k);
                const __m256 vw3 = _mm256_loadu_ps(w3 + k);
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                c00 = _mm256_fmadd_ps(vx0, vw0, c00); c01 = _mm256_fmadd_ps(vx0, vw1, c01);
                c02 = _mm256_fmadd_ps(vx0, vw2, c02); c03 = _mm256_fmadd_ps(vx0, vw3, c03);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                c10 = _mm256_fmadd_ps(vx1, vw0, c10); c11 = _mm256_fmadd_ps(vx1, vw1, c11);
                c12 = _mm256_fmadd_ps(vx1, vw2, c12); c13 = _mm256_fmadd_ps(vx1, vw3, c13);
            }
            float s00 = enc_hsum256(c00) + b0, s01 = enc_hsum256(c01) + b1, s02 = enc_hsum256(c02) + b2, s03 = enc_hsum256(c03) + b3;
            float s10 = enc_hsum256(c10) + b0, s11 = enc_hsum256(c11) + b1, s12 = enc_hsum256(c12) + b2, s13 = enc_hsum256(c13) + b3;
            for (; k < K; ++k) {
                s00 += x0[k]*w0[k]; s01 += x0[k]*w1[k]; s02 += x0[k]*w2[k]; s03 += x0[k]*w3[k];
                s10 += x1[k]*w0[k]; s11 += x1[k]*w1[k]; s12 += x1[k]*w2[k]; s13 += x1[k]*w3[k];
            }
            float * y0 = Y + static_cast<size_t>(m + 0) * N + n;
            float * y1 = Y + static_cast<size_t>(m + 1) * N + n;
            y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
            y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
        }
        for (; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 vx = _mm256_loadu_ps(x0 + k);
                c0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0 + k), c0);
                c1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1 + k), c1);
                c2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2 + k), c2);
                c3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3 + k), c3);
            }
            float s0 = enc_hsum256(c0) + b0, s1 = enc_hsum256(c1) + b1, s2 = enc_hsum256(c2) + b2, s3 = enc_hsum256(c3) + b3;
            for (; k < K; ++k) { s0 += x0[k]*w0[k]; s1 += x0[k]*w1[k]; s2 += x0[k]*w2[k]; s3 += x0[k]*w3[k]; }
            float * y0 = Y + static_cast<size_t>(m) * N + n;
            y0[0] = s0; y0[1] = s1; y0[2] = s2; y0[3] = s3;
        }
    }
    for (; n < N; ++n) {
        const float * w0 = W + static_cast<size_t>(n) * K;
        const float b0 = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            __m256 c0 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) c0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), _mm256_loadu_ps(w0 + k), c0);
            float s0 = enc_hsum256(c0) + b0;
            for (; k < K; ++k) s0 += x0[k] * w0[k];
            Y[static_cast<size_t>(m) * N + n] = s0;
        }
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
void gemm_nt_neon(
    const float * __restrict X,
    const float * __restrict W,
    const float * __restrict bias,
    float * __restrict Y,
    int M, int N, int K) noexcept {

    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const float * w0 = W + static_cast<size_t>(n + 0) * K;
        const float * w1 = W + static_cast<size_t>(n + 1) * K;
        const float * w2 = W + static_cast<size_t>(n + 2) * K;
        const float * w3 = W + static_cast<size_t>(n + 3) * K;
        const float b0 = bias ? bias[n + 0] : 0.0f;
        const float b1 = bias ? bias[n + 1] : 0.0f;
        const float b2 = bias ? bias[n + 2] : 0.0f;
        const float b3 = bias ? bias[n + 3] : 0.0f;

        int m = 0;
        for (; m + 4 <= M; m += 4) {
            const float * x0 = X + static_cast<size_t>(m + 0) * K;
            const float * x1 = X + static_cast<size_t>(m + 1) * K;
            const float * x2 = X + static_cast<size_t>(m + 2) * K;
            const float * x3 = X + static_cast<size_t>(m + 3) * K;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vw0 = vld1q_f32(w0 + k);
                const float32x4_t vw1 = vld1q_f32(w1 + k);
                const float32x4_t vw2 = vld1q_f32(w2 + k);
                const float32x4_t vw3 = vld1q_f32(w3 + k);
                const float32x4_t vx0 = vld1q_f32(x0 + k);
                c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1);
                c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                const float32x4_t vx1 = vld1q_f32(x1 + k);
                c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1);
                c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                const float32x4_t vx2 = vld1q_f32(x2 + k);
                c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1);
                c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                const float32x4_t vx3 = vld1q_f32(x3 + k);
                c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1);
                c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
            }
            float s00 = vaddvq_f32(c00) + b0, s01 = vaddvq_f32(c01) + b1, s02 = vaddvq_f32(c02) + b2, s03 = vaddvq_f32(c03) + b3;
            float s10 = vaddvq_f32(c10) + b0, s11 = vaddvq_f32(c11) + b1, s12 = vaddvq_f32(c12) + b2, s13 = vaddvq_f32(c13) + b3;
            float s20 = vaddvq_f32(c20) + b0, s21 = vaddvq_f32(c21) + b1, s22 = vaddvq_f32(c22) + b2, s23 = vaddvq_f32(c23) + b3;
            float s30 = vaddvq_f32(c30) + b0, s31 = vaddvq_f32(c31) + b1, s32 = vaddvq_f32(c32) + b2, s33 = vaddvq_f32(c33) + b3;
            for (; k < K; ++k) {
                s00 += x0[k]*w0[k]; s01 += x0[k]*w1[k]; s02 += x0[k]*w2[k]; s03 += x0[k]*w3[k];
                s10 += x1[k]*w0[k]; s11 += x1[k]*w1[k]; s12 += x1[k]*w2[k]; s13 += x1[k]*w3[k];
                s20 += x2[k]*w0[k]; s21 += x2[k]*w1[k]; s22 += x2[k]*w2[k]; s23 += x2[k]*w3[k];
                s30 += x3[k]*w0[k]; s31 += x3[k]*w1[k]; s32 += x3[k]*w2[k]; s33 += x3[k]*w3[k];
            }
            float * y0 = Y + static_cast<size_t>(m + 0) * N + n;
            float * y1 = Y + static_cast<size_t>(m + 1) * N + n;
            float * y2 = Y + static_cast<size_t>(m + 2) * N + n;
            float * y3 = Y + static_cast<size_t>(m + 3) * N + n;
            y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
            y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
            y2[0] = s20; y2[1] = s21; y2[2] = s22; y2[3] = s23;
            y3[0] = s30; y3[1] = s31; y3[2] = s32; y3[3] = s33;
        }
        for (; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vx = vld1q_f32(x0 + k);
                c0 = vfmaq_f32(c0, vx, vld1q_f32(w0 + k));
                c1 = vfmaq_f32(c1, vx, vld1q_f32(w1 + k));
                c2 = vfmaq_f32(c2, vx, vld1q_f32(w2 + k));
                c3 = vfmaq_f32(c3, vx, vld1q_f32(w3 + k));
            }
            float s0 = vaddvq_f32(c0) + b0, s1 = vaddvq_f32(c1) + b1;
            float s2 = vaddvq_f32(c2) + b2, s3 = vaddvq_f32(c3) + b3;
            for (; k < K; ++k) { s0 += x0[k]*w0[k]; s1 += x0[k]*w1[k]; s2 += x0[k]*w2[k]; s3 += x0[k]*w3[k]; }
            float * y0 = Y + static_cast<size_t>(m) * N + n;
            y0[0] = s0; y0[1] = s1; y0[2] = s2; y0[3] = s3;
        }
    }
    for (; n < N; ++n) {
        const float * w0 = W + static_cast<size_t>(n) * K;
        const float b0 = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float * x0 = X + static_cast<size_t>(m) * K;
            float32x4_t c0 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) c0 = vfmaq_f32(c0, vld1q_f32(x0 + k), vld1q_f32(w0 + k));
            float s0 = vaddvq_f32(c0) + b0;
            for (; k < K; ++k) s0 += x0[k] * w0[k];
            Y[static_cast<size_t>(m) * N + n] = s0;
        }
    }
}
#endif

void gemm_nt_f32(
    const float * __restrict X,
    const float * __restrict W,
    const float * __restrict bias,
    float * __restrict Y,
    int M, int N, int K) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    if (enc_has_avx512f_fma()) {
        gemm_nt_avx512(X, W, bias, Y, M, N, K);
        return;
    }
    if (enc_has_avx2_fma()) {
        gemm_nt_avx2(X, W, bias, Y, M, N, K);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    gemm_nt_neon(X, W, bias, Y, M, N, K);
    return;
#endif
    // Cache-tiled portable scalar fallback (N outer so W is read once!)
    for (int n = 0; n < N; ++n) {
        const float * wrow = W + static_cast<size_t>(n) * K;
        const float bv = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float * xrow = X + static_cast<size_t>(m) * K;
            float acc = bv;
            for (int k = 0; k < K; ++k) acc += wrow[k] * xrow[k];
            Y[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

// LayerNorm along ne[0] = D for [D, T] tensor
ggml_tensor * layer_norm_dt(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  w,
    ggml_tensor *  b,
    float          eps) {
    ggml_tensor * n = ggml_norm(ctx, x, eps);
    n = ggml_mul(ctx, n, ggml_reshape_2d(ctx, w, w->ne[0], 1));
    return ggml_add(ctx, n, ggml_reshape_2d(ctx, b, b->ne[0], 1));
}

// Linear projection on [D_in, T] -> [D_out, T]
ggml_tensor * linear_dt(
    ggml_context * ctx,
    ggml_tensor *  x,
    ggml_tensor *  w,
    ggml_tensor *  b) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, b->ne[0], 1));
    }
    return y;
}

} // namespace

struct HiggsCodecEncoder::Impl {
    HiggsEncoderConfig cfg;
    std::string        backend_name_str;

    ggml_backend_t        backend      = nullptr;
    bool                  owns_backend = true;
    ggml_context *        ctx_weights  = nullptr;
    ggml_backend_buffer_t buf_weights  = nullptr;
    ggml_gallocr_t        allocr       = nullptr;

    // Acoustic DAC encoder weights
    ggml_tensor *               ac_conv1_w = nullptr;
    ggml_tensor *               ac_conv1_b = nullptr;
    std::vector<AcBlockWeights> ac_blocks;
    SnakeWeights                ac_snake_out;
    ggml_tensor *               ac_conv2_w = nullptr;
    ggml_tensor *               ac_conv2_b = nullptr;

    // HuBERT semantic encoder weights
    std::vector<ggml_tensor *>      hub_fe_conv; // [7]
    ggml_tensor *                   hub_fe0_gn_w = nullptr;
    ggml_tensor *                   hub_fe0_gn_b = nullptr;
    ggml_tensor *                   hub_fp_ln_w  = nullptr;
    ggml_tensor *                   hub_fp_ln_b  = nullptr;
    ggml_tensor *                   hub_fp_proj_w = nullptr;
    ggml_tensor *                   hub_fp_proj_b = nullptr;
    ggml_tensor *                   hub_pos_conv_w = nullptr; // [128, 48, 48, 16]
    ggml_tensor *                   hub_pos_conv_b = nullptr; // [768]
    ggml_tensor *                   hub_enc_ln_w = nullptr;
    ggml_tensor *                   hub_enc_ln_b = nullptr;
    std::vector<HubertLayerWeights> hub_layers;

    // Semantic conv encoder weights
    ggml_tensor *                sem_conv_w = nullptr;
    std::vector<SemBlockWeights> sem_blocks;

    // Host FP32 copies for fusion fc + 8-stage RVQ (~6 MiB total, runs in <1.5 ms on CPU with zero GPU syncs)
    std::vector<float>        fc_w; // [1024, 1024]
    std::vector<float>        fc_b; // [1024]
    std::vector<RvqStageHost> rvq;  // [8]

    ~Impl() { reset(); }

    void reset() {
        if (allocr) {
            ggml_gallocr_free(allocr);
            allocr = nullptr;
        }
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
        ac_blocks.clear();
        hub_fe_conv.clear();
        hub_layers.clear();
        sem_blocks.clear();
        fc_w.clear();
        fc_b.clear();
        rvq.clear();
    }

    // Graph 1: HuBERT + encoder_semantic: wav_16k (padded 160, 160) -> [768, F]
    std::vector<float> run_semantic(std::span<const float> wav_16k_padded, int & out_F) {
        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        const int64_t L0 = static_cast<int64_t>(wav_16k_padded.size());
        ggml_tensor * t_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L0, 1);
        ggml_set_input(t_in);

        // 1. 7-layer CNN feature extractor
        ggml_tensor * x = conv1d_lc_to_cl(ctx, t_in, hub_fe_conv[0], nullptr,
                                          static_cast<int>(cfg.hubert_conv_strides[0]), 0, 1); // [512, L1]
        x = ggml_cont(ctx, ggml_transpose(ctx, x)); // [L1, 512]
        // GroupNorm(512, 512): normalize along time axis ne[0]=L1 for each channel
        x = ggml_norm(ctx, x, 1e-5f);
        x = ggml_add(ctx,
                     ggml_mul(ctx, x, ggml_reshape_2d(ctx, hub_fe0_gn_w, 1, 512)),
                     ggml_reshape_2d(ctx, hub_fe0_gn_b, 1, 512));
        x = ggml_gelu_erf(ctx, x);

        for (size_t i = 1; i < hub_fe_conv.size(); ++i) {
            x = conv1d_lc_to_cl(ctx, x, hub_fe_conv[i], nullptr,
                                static_cast<int>(cfg.hubert_conv_strides[i]), 0, 1); // [512, L_{i+1}]
            x = ggml_gelu_erf(ctx, x);
            if (i + 1 < hub_fe_conv.size()) {
                x = ggml_cont(ctx, ggml_transpose(ctx, x)); // [L_{i+1}, 512]
            }
        }
        // Now x is [512, T]
        const int64_t T = x->ne[1];

        // 2. Feature projection: LN(512) -> Linear(512 -> 768)
        ggml_tensor * proj = layer_norm_dt(ctx, x, hub_fp_ln_w, hub_fp_ln_b, cfg.hubert_ln_eps);
        proj = linear_dt(ctx, proj, hub_fp_proj_w, hub_fp_proj_b); // [768, T]

        // 3. Positional grouped Conv1d (16 groups of 48 -> 48, K=128, pad=64, SamePad drops last 1, GELU)
        ggml_tensor * proj_lc = ggml_cont(ctx, ggml_transpose(ctx, proj)); // [T, 768]
        const int64_t G   = static_cast<int64_t>(cfg.hubert_pos_groups);
        const int64_t Cg  = static_cast<int64_t>(cfg.semantic_dim) / G;
        const int64_t Kp  = static_cast<int64_t>(cfg.hubert_pos_kernel);
        const int     pad = static_cast<int>(Kp / 2);
        const ggml_type pos_im_type = (hub_pos_conv_w->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

        std::vector<ggml_tensor *> group_outs(static_cast<size_t>(G));
        for (int64_t g = 0; g < G; ++g) {
            ggml_tensor * xg = ggml_view_2d(ctx, proj_lc, T, Cg, proj_lc->nb[1],
                                            static_cast<size_t>(g * Cg) * proj_lc->nb[1]);
            ggml_tensor * wg = ggml_view_3d(ctx, hub_pos_conv_w, Kp, Cg, Cg,
                                            hub_pos_conv_w->nb[1], hub_pos_conv_w->nb[2],
                                            static_cast<size_t>(g) * hub_pos_conv_w->nb[3]);
            ggml_tensor * im = ggml_im2col(ctx, wg, ggml_reshape_3d(ctx, xg, T, Cg, 1),
                                           1, 0, pad, 0, 1, 0, false, pos_im_type); // [Kp*Cg, T+1, 1]
            // HubertSamePadLayer: drop final frame when kernel is even (T+1 -> T)
            ggml_tensor * im_t = ggml_view_2d(ctx, im, Kp * Cg, T, im->nb[1], 0);
            ggml_tensor * wg2d = ggml_reshape_2d(ctx, wg, Kp * Cg, Cg);
            group_outs[static_cast<size_t>(g)] = ggml_mul_mat(ctx, wg2d, im_t); // [Cg, T]
        }
        // Binary tree concat along dim 0 -> [768, T]
        while (group_outs.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((group_outs.size() + 1) / 2);
            for (size_t i = 0; i < group_outs.size(); i += 2) {
                if (i + 1 < group_outs.size()) {
                    next.push_back(ggml_concat(ctx, group_outs[i], group_outs[i + 1], 0));
                } else {
                    next.push_back(group_outs[i]);
                }
            }
            group_outs = std::move(next);
        }
        ggml_tensor * pos = ggml_gelu_erf(ctx, ggml_add(ctx, group_outs[0], ggml_reshape_2d(ctx, hub_pos_conv_b, cfg.semantic_dim, 1)));

        // 4. Residual + Encoder LayerNorm -> hs[0]
        ggml_tensor * h      = layer_norm_dt(ctx, ggml_add(ctx, proj, pos), hub_enc_ln_w, hub_enc_ln_b, cfg.hubert_ln_eps);
        ggml_tensor * hs_sum = h;

        // 5. 12 Post-LN HuBERT Transformer Layers
        const int64_t n_heads  = static_cast<int64_t>(cfg.hubert_n_heads);
        const int64_t head_dim = static_cast<int64_t>(cfg.semantic_dim) / n_heads;
        const float   scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (size_t l = 0; l < hub_layers.size(); ++l) {
            const auto & lw = hub_layers[l];
            ggml_tensor * q = ggml_reshape_3d(ctx, linear_dt(ctx, h, lw.attn_q_w, lw.attn_q_b), head_dim, n_heads, T);
            ggml_tensor * k = ggml_reshape_3d(ctx, linear_dt(ctx, h, lw.attn_k_w, lw.attn_k_b), head_dim, n_heads, T);
            ggml_tensor * v = ggml_reshape_3d(ctx, linear_dt(ctx, h, lw.attn_v_w, lw.attn_v_b), head_dim, n_heads, T);

            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3); // [D, T, H]
            ggml_tensor * kp = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_dim, T, n_heads));
            ggml_tensor * vp = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3),
                                        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_dim, T, n_heads));
            ggml_tensor * ao = ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr, scale, 0.0f, 0.0f); // [D, H, T, 1]
            ao = ggml_reshape_2d(ctx, ao, cfg.semantic_dim, T);
            ao = linear_dt(ctx, ao, lw.attn_o_w, lw.attn_o_b);

            h = layer_norm_dt(ctx, ggml_add(ctx, h, ao), lw.attn_ln_w, lw.attn_ln_b, cfg.hubert_ln_eps);

            ggml_tensor * ff = ggml_gelu_erf(ctx, linear_dt(ctx, h, lw.ffn_up_w, lw.ffn_up_b));
            ff = linear_dt(ctx, ff, lw.ffn_dn_w, lw.ffn_dn_b);
            h  = layer_norm_dt(ctx, ggml_add(ctx, h, ff), lw.ffn_ln_w, lw.ffn_ln_b, cfg.hubert_ln_eps);

            hs_sum = ggml_add(ctx, hs_sum, h);
        }

        // 6. Average all 13 hidden states + decimate by semantic_downsample (::2)
        const float inv_n = 1.0f / static_cast<float>(hub_layers.size() + 1);
        ggml_tensor * sem_in = ggml_scale(ctx, hs_sum, inv_n); // [768, T]
        const int64_t ds = static_cast<int64_t>(cfg.semantic_downsample);
        const int64_t F  = (T + ds - 1) / ds;
        if (ds > 1) {
            sem_in = ggml_cont(ctx, ggml_view_2d(ctx, sem_in, cfg.semantic_dim, F,
                                                 sem_in->nb[1] * static_cast<size_t>(ds), 0)); // [768, F]
        }

        // 7. encoder_semantic: conv(K=3,p=1) -> 2 x (2x ELU ResUnit + conv(K=3,p=1,bias))
        ggml_tensor * s = ggml_cont(ctx, ggml_transpose(ctx, sem_in)); // [F, 768]
        s = conv1d_lc_to_cl(ctx, s, sem_conv_w, nullptr, 1, 1, 1);     // [768, F]
        s = ggml_cont(ctx, ggml_transpose(ctx, s));                    // [F, 768]

        for (size_t b = 0; b < sem_blocks.size(); ++b) {
            const auto & blk = sem_blocks[b];
            for (size_t r = 0; r < blk.res.size(); ++r) {
                const auto & ru = blk.res[r];
                ggml_tensor * u = ggml_elu(ctx, s);
                u = conv1d_lc_to_cl(ctx, u, ru.conv1_w, nullptr, 1, 1, 1); // [768, F]
                u = ggml_elu(ctx, u);
                u = ggml_mul_mat(ctx, ru.conv2_w, u);                       // [768, F] (K=1 direct GEMM!)
                s = ggml_add(ctx, s, ggml_cont(ctx, ggml_transpose(ctx, u))); // [F, 768]
            }
            s = conv1d_lc_to_cl(ctx, s, blk.conv_w, blk.conv_b, 1, 1, 1); // [768, F]
            if (b + 1 < sem_blocks.size()) {
                s = ggml_cont(ctx, ggml_transpose(ctx, s));               // [F, 768]
            }
        }
        // Final s is [768, F]
        ggml_set_output(s);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, s);
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("HiggsCodecEncoder: semantic gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(t_in, wav_16k_padded.data(), 0, wav_16k_padded.size() * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("HiggsCodecEncoder: semantic graph_compute failed");
        }

        out_F = static_cast<int>(F);
        std::vector<float> out(static_cast<size_t>(ggml_nelements(s)));
        ggml_backend_tensor_get(s, out.data(), 0, out.size() * sizeof(float));
        ggml_free(ctx);
        return out;
    }

    // Graph 2: DAC Acoustic Encoder: wav_24k -> [256, F]
    std::vector<float> run_acoustic(std::span<const float> wav_24k, int & out_F) {
        const size_t max_nodes = 2048;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, ctx_buf.data(), true});

        const int64_t L0 = static_cast<int64_t>(wav_24k.size());
        ggml_tensor * t_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L0, 1);
        ggml_set_input(t_in);

        // ABBA-proven zero-transpose F16/F32 LC-GEMM on high-L blocks (kill-switch: GGML_ARIFI_HIGGS_ENC_LC_GEMM=0)
        const char * env_lc = std::getenv("GGML_ARIFI_HIGGS_ENC_LC_GEMM");
        const bool use_lc_gemm = !(env_lc && std::strcmp(env_lc, "0") == 0);
        int64_t lc_max_c = 256;
        if (const char * env_maxc = std::getenv("GGML_ARIFI_HIGGS_ENC_LC_MAX_C")) {
            const int v = std::atoi(env_maxc);
            if (v > 0) lc_max_c = v;
        }

        // 1. conv1(1 -> 64, K=7, p=3) -> [L0, 64]
        ggml_tensor * x = nullptr;
        if (use_lc_gemm && (ac_conv1_w->type == GGML_TYPE_F32 || ac_conv1_w->type == GGML_TYPE_F16)) {
            x = conv1d_lc_to_lc(ctx, t_in, ac_conv1_w, ac_conv1_b, 1, 3, 1);           // [L0, 64] directly!
        } else {
            x = conv1d_lc_to_cl(ctx, t_in, ac_conv1_w, ac_conv1_b, 1, 3, 1);           // [64, L0]
            x = ggml_cont(ctx, ggml_transpose(ctx, x));                                // [L0, 64]
        }

        // 2. 5 Downsampling Blocks [8, 5, 4, 2, 3]
        constexpr int kDilations[3] = {1, 3, 9};
        for (size_t b = 0; b < ac_blocks.size(); ++b) {
            const auto & blk    = ac_blocks[b];
            const int    stride = static_cast<int>(cfg.downsampling_ratios[b]);
            const int    pad    = (stride + 1) / 2;
            const int64_t C_in  = x->ne[1];
            const int64_t L_cur = x->ne[0];
            const bool block_lc = use_lc_gemm && (C_in <= lc_max_c);

            for (size_t r = 0; r < 3; ++r) {
                const auto & ru = blk.res[r];
                const int d     = kDilations[r];
                const int rpad  = 3 * d;

                ggml_tensor * h = apply_snake_lc(ctx, x, ru.snake1);                         // [L, C]
                if (block_lc && (ru.conv1_w->type == GGML_TYPE_F32 || ru.conv1_w->type == GGML_TYPE_F16)) {
                    h = conv1d_lc_to_lc(ctx, h, ru.conv1_w, ru.conv1_b, 1, rpad, d);         // [L, C] directly!
                    h = apply_snake_lc(ctx, h, ru.snake2);                                   // [L, C]
                    if (ru.conv2_w->type == GGML_TYPE_F16) {
                        ggml_tensor * ht_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C_in, L_cur);
                        ggml_tensor * ht = ggml_cpy(ctx, ggml_transpose(ctx, h), ht_dst);    // [C, L] F16
                        h = ggml_mul_mat(ctx, ht, ru.conv2_w);                               // [L, C] directly!
                    } else {
                        ggml_tensor * ht = ggml_cont(ctx, ggml_transpose(ctx, h));           // [C, L] F32
                        h = ggml_mul_mat(ctx, ht, ru.conv2_w);                               // [L, C] directly!
                    }
                    h = ggml_add(ctx, h, ggml_reshape_2d(ctx, ru.conv2_b, 1, C_in));         // [L, C]
                    x = ggml_add(ctx, x, h);                                                 // [L, C]
                } else {
                    h = conv1d_lc_to_cl(ctx, h, ru.conv1_w, ru.conv1_b, 1, rpad, d);         // [C, L]
                    h = ggml_cont(ctx, ggml_transpose(ctx, h));                              // [L, C]
                    h = apply_snake_lc(ctx, h, ru.snake2);                                   // [L, C]
                    h = ggml_mul_mat(ctx, ru.conv2_w, ggml_cont(ctx, ggml_transpose(ctx, h))); // [C, L]
                    h = ggml_add(ctx, h, ggml_reshape_2d(ctx, ru.conv2_b, ru.conv2_b->ne[0], 1)); // [C, L]
                    x = ggml_add(ctx, x, ggml_cont(ctx, ggml_transpose(ctx, h)));            // [L, C]
                }
            }

            x = apply_snake_lc(ctx, x, blk.snake1);                                          // [L, C]
            const int64_t C_out = blk.conv1_b->ne[0];
            if (use_lc_gemm && (C_out <= lc_max_c) &&
                (blk.conv1_w->type == GGML_TYPE_F32 || blk.conv1_w->type == GGML_TYPE_F16)) {
                x = conv1d_lc_to_lc(ctx, x, blk.conv1_w, blk.conv1_b, stride, pad, 1);       // [L/s, 2C] directly!
            } else {
                x = conv1d_lc_to_cl(ctx, x, blk.conv1_w, blk.conv1_b, stride, pad, 1);       // [2C, L/s]
                x = ggml_cont(ctx, ggml_transpose(ctx, x));                                  // [L/s, 2C]
            }
        }

        // 3. Final Snake + conv2(2048 -> 256, K=3, p=1) -> [256, F]
        x = apply_snake_lc(ctx, x, ac_snake_out);
        ggml_tensor * out_t = conv1d_lc_to_cl(ctx, x, ac_conv2_w, ac_conv2_b, 1, 1, 1); // [256, F]
        ggml_set_output(out_t);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, out_t);
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            ggml_free(ctx);
            throw std::runtime_error("HiggsCodecEncoder: acoustic gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(t_in, wav_24k.data(), 0, wav_24k.size() * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error("HiggsCodecEncoder: acoustic graph_compute failed");
        }

        out_F = static_cast<int>(out_t->ne[1]);
        std::vector<float> out(static_cast<size_t>(ggml_nelements(out_t)));
        ggml_backend_tensor_get(out_t, out.data(), 0, out.size() * sizeof(float));
        ggml_free(ctx);
        return out;
    }

    // Fusion fc + 8-stage Euclidean RVQ in FP32 on CPU
    std::vector<int32_t> run_rvq(const std::vector<float> & e_ac, const std::vector<float> & e_sem, int F) const {
        const int ac_d  = static_cast<int>(cfg.acoustic_dim);  // 256
        const int sem_d = static_cast<int>(cfg.semantic_dim);  // 768
        const int H     = static_cast<int>(cfg.hidden_size);   // 1024
        const int D     = static_cast<int>(cfg.codebook_dim);  // 64
        const int K     = static_cast<int>(cfg.codebook_size); // 1024
        const int n_cb  = static_cast<int>(cfg.n_codebooks);   // 8

        const char * env_rvq = std::getenv("GGML_ARIFI_HIGGS_ENC_FAST_RVQ");
        const bool fast_rvq = !(env_rvq && std::strcmp(env_rvq, "0") == 0);

        if (fast_rvq) {
            // Batched cache-tiled SIMD RVQ: every weight matrix is streamed ONCE across all F frames!
            std::vector<float> cat_all(static_cast<size_t>(F) * H);
            for (int f = 0; f < F; ++f) {
                float * dst = cat_all.data() + static_cast<size_t>(f) * H;
                std::memcpy(dst,        e_ac.data()  + static_cast<size_t>(f) * ac_d,  static_cast<size_t>(ac_d)  * sizeof(float));
                std::memcpy(dst + ac_d, e_sem.data() + static_cast<size_t>(f) * sem_d, static_cast<size_t>(sem_d) * sizeof(float));
            }
            std::vector<float> residual(static_cast<size_t>(F) * H);
            gemm_nt_f32(cat_all.data(), fc_w.data(), fc_b.data(), residual.data(), F, H, H);

            std::vector<int32_t> codes(static_cast<size_t>(n_cb) * F, 0);
            std::vector<float> z_all(static_cast<size_t>(F) * D);
            std::vector<float> dots_all(static_cast<size_t>(F) * K);
            std::vector<float> ek_all(static_cast<size_t>(F) * D);
            std::vector<float> sub_all(static_cast<size_t>(F) * H);

            for (int q = 0; q < n_cb; ++q) {
                const auto & st = rvq[static_cast<size_t>(q)];
                gemm_nt_f32(residual.data(), st.proj_in_w.data(), st.proj_in_b.data(), z_all.data(), F, D, H);
                gemm_nt_f32(z_all.data(), st.embed.data(), nullptr, dots_all.data(), F, K, D);

                for (int f = 0; f < F; ++f) {
                    const float * drow = dots_all.data() + static_cast<size_t>(f) * K;
                    int   best_k = 0;
                    float best_s = -std::numeric_limits<float>::infinity();
                    for (int k = 0; k < K; ++k) {
                        const float score = 2.0f * drow[k] - st.embed_norm2[static_cast<size_t>(k)];
                        if (score > best_s) {
                            best_s = score;
                            best_k = k;
                        }
                    }
                    codes[static_cast<size_t>(q) * F + f] = best_k;
                    if (q + 1 < n_cb) {
                        std::memcpy(ek_all.data() + static_cast<size_t>(f) * D,
                                    st.embed.data() + static_cast<size_t>(best_k) * D,
                                    static_cast<size_t>(D) * sizeof(float));
                    }
                }

                if (q + 1 < n_cb) {
                    gemm_nt_f32(ek_all.data(), st.proj_out_w.data(), st.proj_out_b.data(), sub_all.data(), F, H, D);
                    const size_t total_elems = static_cast<size_t>(F) * H;
                    for (size_t i = 0; i < total_elems; ++i) {
                        residual[i] -= sub_all[i];
                    }
                }
            }
            return codes;
        }

        // Reference scalar path (GGML_ARIFI_HIGGS_ENC_FAST_RVQ=0)
        // Concatenate [e_acoustic, e_semantic] per frame and apply fc -> residual [F, 1024]
        std::vector<float> residual(static_cast<size_t>(F) * H);
        std::vector<float> cat(static_cast<size_t>(H));
        for (int f = 0; f < F; ++f) {
            std::memcpy(cat.data(), e_ac.data() + static_cast<size_t>(f) * ac_d, static_cast<size_t>(ac_d) * sizeof(float));
            std::memcpy(cat.data() + ac_d, e_sem.data() + static_cast<size_t>(f) * sem_d, static_cast<size_t>(sem_d) * sizeof(float));
            float * dst = residual.data() + static_cast<size_t>(f) * H;
            for (int o = 0; o < H; ++o) {
                const float * wrow = fc_w.data() + static_cast<size_t>(o) * H;
                float acc = fc_b[static_cast<size_t>(o)];
                for (int i = 0; i < H; ++i) acc += wrow[i] * cat[i];
                dst[o] = acc;
            }
        }

        std::vector<int32_t> codes(static_cast<size_t>(n_cb) * F, 0);
        std::vector<float> z(static_cast<size_t>(D));

        for (int q = 0; q < n_cb; ++q) {
            const auto & st = rvq[static_cast<size_t>(q)];
            for (int f = 0; f < F; ++f) {
                float * res_f = residual.data() + static_cast<size_t>(f) * H;

                // project_in: [64, 1024] @ res_f + bias
                for (int d = 0; d < D; ++d) {
                    const float * wrow = st.proj_in_w.data() + static_cast<size_t>(d) * H;
                    float acc = st.proj_in_b[static_cast<size_t>(d)];
                    for (int i = 0; i < H; ++i) acc += wrow[i] * res_f[i];
                    z[static_cast<size_t>(d)] = acc;
                }

                // Nearest Euclidean codebook entry: maximize 2 * dot(z, e_k) - ||e_k||^2
                int   best_k = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < K; ++k) {
                    const float * ek = st.embed.data() + static_cast<size_t>(k) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += z[static_cast<size_t>(d)] * ek[d];
                    const float score = 2.0f * dot - st.embed_norm2[static_cast<size_t>(k)];
                    if (score > best_s) {
                        best_s = score;
                        best_k = k;
                    }
                }
                codes[static_cast<size_t>(q) * F + f] = best_k;

                // project_out(embed[best_k]) and subtract from residual (skip on last codebook)
                if (q + 1 < n_cb) {
                    const float * ek = st.embed.data() + static_cast<size_t>(best_k) * D;
                    for (int o = 0; o < H; ++o) {
                        const float * wrow = st.proj_out_w.data() + static_cast<size_t>(o) * D;
                        float acc = st.proj_out_b[static_cast<size_t>(o)];
                        for (int d = 0; d < D; ++d) acc += wrow[d] * ek[d];
                        res_f[o] -= acc;
                    }
                }
            }
        }
        return codes;
    }
};

HiggsCodecEncoder::HiggsCodecEncoder() : impl_(std::make_unique<Impl>()) {}
HiggsCodecEncoder::~HiggsCodecEncoder() = default;
HiggsCodecEncoder::HiggsCodecEncoder(HiggsCodecEncoder &&) noexcept = default;
HiggsCodecEncoder & HiggsCodecEncoder::operator=(HiggsCodecEncoder &&) noexcept = default;

bool HiggsCodecEncoder::is_loaded() const noexcept {
    return impl_ && impl_->backend != nullptr && impl_->buf_weights != nullptr;
}

void HiggsCodecEncoder::unload() {
    if (impl_) impl_->reset();
}

const HiggsEncoderConfig & HiggsCodecEncoder::config() const noexcept {
    return impl_->cfg;
}

const std::string & HiggsCodecEncoder::backend_name() const noexcept {
    return impl_->backend_name_str;
}

// Exact torchaudio.functional.resample polyphase windowed-sinc implementation
std::vector<float> HiggsCodecEncoder::resample_sinc(
    std::span<const float> in,
    int                    orig_freq,
    int                    new_freq,
    bool                   kaiser_best) {
    if (in.empty() || orig_freq <= 0 || new_freq <= 0) return {};
    if (orig_freq == new_freq) return std::vector<float>(in.begin(), in.end());

    const int g    = std::gcd(orig_freq, new_freq);
    const int orig = orig_freq / g;
    const int newf = new_freq / g;

    const int    lpf_width = kaiser_best ? 64 : 6;
    const double rolloff   = kaiser_best ? 0.9475937167399596 : 0.99;
    const double beta      = 14.769656459379392;
    const double inv_i0    = kaiser_best ? (1.0 / bessel_i0(beta)) : 1.0;

    const double base_freq = static_cast<double>(std::min(orig, newf)) * rolloff;
    const int    width     = static_cast<int>(std::ceil(static_cast<double>(lpf_width) * orig / base_freq));
    const int    klen      = 2 * width + orig;
    const double scale     = base_freq / static_cast<double>(orig);

    // Build polyphase kernel [newf, klen]
    std::vector<double> kernel(static_cast<size_t>(newf) * static_cast<size_t>(klen), 0.0);
    for (int p = 0; p < newf; ++p) {
        double * kp = kernel.data() + static_cast<size_t>(p) * klen;
        const double p_off = -static_cast<double>(p) / static_cast<double>(newf);
        for (int j = 0; j < klen; ++j) {
            const double idx = static_cast<double>(-width + j) / static_cast<double>(orig);
            double t = (p_off + idx) * base_freq;
            if (t < -lpf_width) t = -lpf_width;
            if (t >  lpf_width) t =  lpf_width;
            double win = 0.0;
            if (kaiser_best) {
                const double ratio = t / static_cast<double>(lpf_width);
                const double arg   = 1.0 - ratio * ratio;
                win = (arg > 0.0) ? (bessel_i0(beta * std::sqrt(arg)) * inv_i0) : 0.0;
            } else {
                const double c = std::cos(t * kPi / (2.0 * static_cast<double>(lpf_width)));
                win = c * c;
            }
            const double sinc = (std::abs(t) < 1e-12) ? 1.0 : (std::sin(kPi * t) / (kPi * t));
            kp[j] = sinc * win * scale;
        }
    }

    const int64_t in_len  = static_cast<int64_t>(in.size());
    const int64_t out_len = (static_cast<int64_t>(newf) * in_len + orig - 1) / orig;
    const int64_t n_blk   = (out_len + newf - 1) / newf;
    std::vector<float> out(static_cast<size_t>(out_len), 0.0f);

    for (int64_t b = 0; b < n_blk; ++b) {
        const int64_t base_in = b * orig - width;
        for (int p = 0; p < newf; ++p) {
            const int64_t m = b * newf + p;
            if (m >= out_len) break;
            const double * kp = kernel.data() + static_cast<size_t>(p) * klen;
            const int j_lo = static_cast<int>(std::max<int64_t>(0, -base_in));
            const int j_hi = static_cast<int>(std::min<int64_t>(klen, in_len - base_in));
            double acc = 0.0;
            for (int j = j_lo; j < j_hi; ++j) {
                acc += kp[j] * static_cast<double>(in[static_cast<size_t>(base_in + j)]);
            }
            out[static_cast<size_t>(m)] = static_cast<float>(acc);
        }
    }
    return out;
}

void HiggsCodecEncoder::raise_quiet(std::vector<float> & audio) {
    if (audio.empty()) return;
    double sum_sq  = 0.0;
    float  max_abs = 0.0f;
    for (float s : audio) {
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
        const float a = std::abs(s);
        if (a > max_abs) max_abs = a;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(audio.size()));
    if (rms <= 0.0 || 20.0 * std::log10(rms) >= -40.0) {
        return;
    }
    const double target_rms = std::pow(10.0, -20.0 / 20.0);
    const double gain       = std::min(target_rms / rms, 0.99 / static_cast<double>(std::max(max_abs, 1e-12f)));
    const float  gf         = static_cast<float>(gain);
    for (float & s : audio) s *= gf;
}

int HiggsCodecEncoder::compute_speech_frames(std::span<const float> audio_24k, int sample_rate, int frame_rate) {
    const int window = sample_rate / 100; // 10 ms window = 240 samples at 24 kHz
    const int count  = static_cast<int>(audio_24k.size()) / window;
    if (count <= 0) {
        return static_cast<int>(std::lround((static_cast<double>(audio_24k.size()) / sample_rate) * frame_rate));
    }
    const int used = count * window;
    double sum_sq = 0.0;
    for (int i = 0; i < used; ++i) {
        const double v = static_cast<double>(audio_24k[static_cast<size_t>(i)]);
        sum_sq += v * v;
    }
    const double rms   = std::max(std::sqrt(sum_sq / static_cast<double>(used)), 1e-8);
    const double scale = 0.1 / rms;

    std::vector<int> loud;
    loud.reserve(static_cast<size_t>(count));
    for (int w = 0; w < count; ++w) {
        double wsq = 0.0;
        const int base = w * window;
        for (int j = 0; j < window; ++j) {
            const double v = static_cast<double>(audio_24k[static_cast<size_t>(base + j)]) * scale;
            wsq += v * v;
        }
        const double db = 20.0 * std::log10(std::sqrt(wsq / static_cast<double>(window)) + 1e-10);
        if (db >= -50.0) {
            loud.push_back(w);
        }
    }
    if (loud.empty()) {
        return static_cast<int>(std::lround((static_cast<double>(audio_24k.size()) / sample_rate) * frame_rate));
    }
    int kept = static_cast<int>(loud.size());
    for (size_t i = 1; i < loud.size(); ++i) {
        const int gap = loud[i] - loud[i - 1] - 1;
        kept += std::min(gap, 50); // max_pause = 0.5s = 50 windows
    }
    const int first = loud.front();
    const int last  = loud.back();
    const int edges = std::min(first, 10) + std::min(count - 1 - last, 20); // lead=0.1s, trail=0.2s
    const double secs = static_cast<double>(kept + edges) / 100.0;
    return static_cast<int>(std::lround(secs * static_cast<double>(frame_rate)));
}

bool HiggsCodecEncoder::load(const std::string & gguf_path, HiggsEncoderLoadOptions opts, std::string * err) {
    impl_->reset();

    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
    } else {
        impl_->backend      = static_cast<ggml_backend_t>(create_shared_gpu_backend(opts.use_vulkan, opts.gpu_device, opts.cpu_threads));
        impl_->owns_backend = true;
    }
    if (!impl_->backend) {
        if (err) *err = "Failed to initialize ggml backend for HiggsCodecEncoder";
        return false;
    }
    impl_->backend_name_str = ggml_backend_name(impl_->backend);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gparams{true, &ctx_meta};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !ctx_meta) {
        if (err) *err = "Failed to open HiggsEncoder GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        impl_->reset();
        return false;
    }
    impl_->ctx_weights = ctx_meta;

    auto & c = impl_->cfg;
    c.sample_rate          = get_u32_kv(gctx, "higgs_enc.sample_rate", 24000);
    c.semantic_sample_rate = get_u32_kv(gctx, "higgs_enc.semantic_sample_rate", 16000);
    c.hop_length           = get_u32_kv(gctx, "higgs_enc.hop_length", 960);
    c.n_codebooks          = get_u32_kv(gctx, "higgs_enc.n_codebooks", 8);
    c.codebook_size        = get_u32_kv(gctx, "higgs_enc.codebook_size", 1024);
    c.codebook_dim         = get_u32_kv(gctx, "higgs_enc.codebook_dim", 64);
    c.hidden_size          = get_u32_kv(gctx, "higgs_enc.hidden_size", 1024);
    c.acoustic_dim         = get_u32_kv(gctx, "higgs_enc.acoustic_dim", 256);
    c.semantic_dim         = get_u32_kv(gctx, "higgs_enc.semantic_dim", 768);
    c.semantic_downsample  = get_u32_kv(gctx, "higgs_enc.semantic_downsample", 2);
    c.downsampling_ratios  = get_u32_arr(gctx, "higgs_enc.downsampling_ratios", {8, 5, 4, 2, 3});
    c.hubert_n_layers      = get_u32_kv(gctx, "higgs_enc.hubert.n_layers", 12);
    c.hubert_n_heads       = get_u32_kv(gctx, "higgs_enc.hubert.n_heads", 12);
    c.hubert_pos_groups    = get_u32_kv(gctx, "higgs_enc.hubert.pos_conv_groups", 16);
    c.hubert_pos_kernel    = get_u32_kv(gctx, "higgs_enc.hubert.pos_conv_kernel", 128);
    c.hubert_ln_eps        = get_f32_kv(gctx, "higgs_enc.hubert.ln_eps", 1e-5f);
    c.hubert_conv_kernels  = get_u32_arr(gctx, "higgs_enc.hubert.conv_kernels", {10, 3, 3, 3, 3, 2, 2});
    c.hubert_conv_strides  = get_u32_arr(gctx, "higgs_enc.hubert.conv_strides", {5, 2, 2, 2, 2, 2, 2});

    impl_->buf_weights = ggml_backend_alloc_ctx_tensors(ctx_meta, impl_->backend);
    if (!impl_->buf_weights) {
        if (err) *err = "Failed to allocate HiggsEncoder weight buffer on " + impl_->backend_name_str;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }
    ggml_backend_buffer_set_usage(impl_->buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to open HiggsEncoder GGUF for streaming: " + gguf_path;
        gguf_free(gctx);
        impl_->reset();
        return false;
    }

    impl_->rvq.resize(c.n_codebooks);
    const size_t  data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors   = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;

    auto copy_f32_host = [&](std::vector<float> & dst, const std::vector<uint8_t> & src) {
        dst.resize(src.size() / sizeof(float));
        std::memcpy(dst.data(), src.data(), src.size());
    };

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_meta, cname);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offset = data_offset + gguf_get_tensor_offset(gctx, i);
        staging.resize(nbytes);
        fin.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes))) {
            if (err) *err = std::string("Short read on HiggsEncoder tensor: ") + cname;
            gguf_free(gctx);
            impl_->reset();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);

        const std::string name(cname);
        if (name == "fc.weight")      copy_f32_host(impl_->fc_w, staging);
        else if (name == "fc.bias")   copy_f32_host(impl_->fc_b, staging);
        else if (name.rfind("rvq.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            if (dot != std::string::npos) {
                const int q = std::stoi(name.substr(4, dot - 4));
                const std::string sub = name.substr(dot + 1);
                if (q >= 0 && q < static_cast<int>(c.n_codebooks)) {
                    auto & rs = impl_->rvq[static_cast<size_t>(q)];
                    if      (sub == "proj_in.weight")  copy_f32_host(rs.proj_in_w, staging);
                    else if (sub == "proj_in.bias")    copy_f32_host(rs.proj_in_b, staging);
                    else if (sub == "proj_out.weight") copy_f32_host(rs.proj_out_w, staging);
                    else if (sub == "proj_out.bias")   copy_f32_host(rs.proj_out_b, staging);
                    else if (sub == "embed")           copy_f32_host(rs.embed, staging);
                    else if (sub == "embed_norm2")     copy_f32_host(rs.embed_norm2, staging);
                }
            }
        }
    }
    gguf_free(gctx);

    // Bind tensor descriptors
    auto make_1xC_leaf = [](ggml_tensor * t) {
        if (t && t->ne[1] == 1 && t->ne[0] > 1) {
            const int64_t C = t->ne[0];
            t->ne[0] = 1;
            t->ne[1] = C;
            t->nb[0] = ggml_type_size(t->type);
            t->nb[1] = t->nb[0];
            t->nb[2] = t->nb[1] * C;
            t->nb[3] = t->nb[2];
        }
    };
    auto bind_snake = [&](SnakeWeights & sw, const std::string & pfx) -> bool {
        sw.alpha     = req_tensor(ctx_meta, pfx + ".alpha", err);
        sw.inv_alpha = req_tensor(ctx_meta, pfx + ".inv_alpha", err);
        make_1xC_leaf(sw.alpha);
        make_1xC_leaf(sw.inv_alpha);
        return sw.alpha && sw.inv_alpha;
    };

    // 1. Acoustic DAC encoder
    impl_->ac_conv1_w = req_tensor(ctx_meta, "ac.conv1.weight", err);
    impl_->ac_conv1_b = req_tensor(ctx_meta, "ac.conv1.bias", err);
    if (!impl_->ac_conv1_w || !impl_->ac_conv1_b) { impl_->reset(); return false; }

    impl_->ac_blocks.resize(c.downsampling_ratios.size());
    for (size_t b = 0; b < c.downsampling_ratios.size(); ++b) {
        const std::string bp = "ac.blk." + std::to_string(b);
        auto & blk = impl_->ac_blocks[b];
        for (size_t r = 0; r < 3; ++r) {
            const std::string rp = bp + ".res." + std::to_string(r);
            auto & ru = blk.res[r];
            if (!bind_snake(ru.snake1, rp + ".snake1")) { impl_->reset(); return false; }
            ru.conv1_w = req_tensor(ctx_meta, rp + ".conv1.weight", err);
            ru.conv1_b = req_tensor(ctx_meta, rp + ".conv1.bias", err);
            if (!bind_snake(ru.snake2, rp + ".snake2")) { impl_->reset(); return false; }
            ru.conv2_w = req_tensor(ctx_meta, rp + ".conv2.weight", err);
            ru.conv2_b = req_tensor(ctx_meta, rp + ".conv2.bias", err);
            if (!ru.conv1_w || !ru.conv1_b || !ru.conv2_w || !ru.conv2_b) { impl_->reset(); return false; }
        }
        if (!bind_snake(blk.snake1, bp + ".snake1")) { impl_->reset(); return false; }
        blk.conv1_w = req_tensor(ctx_meta, bp + ".conv1.weight", err);
        blk.conv1_b = req_tensor(ctx_meta, bp + ".conv1.bias", err);
        if (!blk.conv1_w || !blk.conv1_b) { impl_->reset(); return false; }
    }
    if (!bind_snake(impl_->ac_snake_out, "ac.snake_out")) { impl_->reset(); return false; }
    impl_->ac_conv2_w = req_tensor(ctx_meta, "ac.conv2.weight", err);
    impl_->ac_conv2_b = req_tensor(ctx_meta, "ac.conv2.bias", err);
    if (!impl_->ac_conv2_w || !impl_->ac_conv2_b) { impl_->reset(); return false; }

    // 2. HuBERT semantic encoder
    impl_->hub_fe_conv.resize(c.hubert_conv_kernels.size());
    for (size_t i = 0; i < c.hubert_conv_kernels.size(); ++i) {
        impl_->hub_fe_conv[i] = req_tensor(ctx_meta, "hub.fe." + std::to_string(i) + ".conv.weight", err);
        if (!impl_->hub_fe_conv[i]) { impl_->reset(); return false; }
    }
    impl_->hub_fe0_gn_w   = req_tensor(ctx_meta, "hub.fe.0.gn.weight", err);
    impl_->hub_fe0_gn_b   = req_tensor(ctx_meta, "hub.fe.0.gn.bias", err);
    impl_->hub_fp_ln_w    = req_tensor(ctx_meta, "hub.fp.ln.weight", err);
    impl_->hub_fp_ln_b    = req_tensor(ctx_meta, "hub.fp.ln.bias", err);
    impl_->hub_fp_proj_w  = req_tensor(ctx_meta, "hub.fp.proj.weight", err);
    impl_->hub_fp_proj_b  = req_tensor(ctx_meta, "hub.fp.proj.bias", err);
    impl_->hub_pos_conv_w = req_tensor(ctx_meta, "hub.pos_conv.weight", err);
    impl_->hub_pos_conv_b = req_tensor(ctx_meta, "hub.pos_conv.bias", err);
    impl_->hub_enc_ln_w   = req_tensor(ctx_meta, "hub.enc.ln.weight", err);
    impl_->hub_enc_ln_b   = req_tensor(ctx_meta, "hub.enc.ln.bias", err);
    if (!impl_->hub_fe0_gn_w || !impl_->hub_fe0_gn_b || !impl_->hub_fp_ln_w || !impl_->hub_fp_ln_b ||
        !impl_->hub_fp_proj_w || !impl_->hub_fp_proj_b || !impl_->hub_pos_conv_w || !impl_->hub_pos_conv_b ||
        !impl_->hub_enc_ln_w || !impl_->hub_enc_ln_b) {
        impl_->reset();
        return false;
    }

    impl_->hub_layers.resize(c.hubert_n_layers);
    for (uint32_t l = 0; l < c.hubert_n_layers; ++l) {
        const std::string lp = "hub.blk." + std::to_string(l);
        auto & lw = impl_->hub_layers[l];
        lw.attn_q_w  = req_tensor(ctx_meta, lp + ".attn_q.weight", err);
        lw.attn_q_b  = req_tensor(ctx_meta, lp + ".attn_q.bias", err);
        lw.attn_k_w  = req_tensor(ctx_meta, lp + ".attn_k.weight", err);
        lw.attn_k_b  = req_tensor(ctx_meta, lp + ".attn_k.bias", err);
        lw.attn_v_w  = req_tensor(ctx_meta, lp + ".attn_v.weight", err);
        lw.attn_v_b  = req_tensor(ctx_meta, lp + ".attn_v.bias", err);
        lw.attn_o_w  = req_tensor(ctx_meta, lp + ".attn_o.weight", err);
        lw.attn_o_b  = req_tensor(ctx_meta, lp + ".attn_o.bias", err);
        lw.attn_ln_w = req_tensor(ctx_meta, lp + ".attn_ln.weight", err);
        lw.attn_ln_b = req_tensor(ctx_meta, lp + ".attn_ln.bias", err);
        lw.ffn_up_w  = req_tensor(ctx_meta, lp + ".ffn_up.weight", err);
        lw.ffn_up_b  = req_tensor(ctx_meta, lp + ".ffn_up.bias", err);
        lw.ffn_dn_w  = req_tensor(ctx_meta, lp + ".ffn_down.weight", err);
        lw.ffn_dn_b  = req_tensor(ctx_meta, lp + ".ffn_down.bias", err);
        lw.ffn_ln_w  = req_tensor(ctx_meta, lp + ".ffn_ln.weight", err);
        lw.ffn_ln_b  = req_tensor(ctx_meta, lp + ".ffn_ln.bias", err);
        if (!lw.attn_q_w || !lw.attn_q_b || !lw.attn_k_w || !lw.attn_k_b ||
            !lw.attn_v_w || !lw.attn_v_b || !lw.attn_o_w || !lw.attn_o_b ||
            !lw.attn_ln_w || !lw.attn_ln_b || !lw.ffn_up_w || !lw.ffn_up_b ||
            !lw.ffn_dn_w || !lw.ffn_dn_b || !lw.ffn_ln_w || !lw.ffn_ln_b) {
            impl_->reset();
            return false;
        }
    }

    // 3. Semantic conv encoder
    impl_->sem_conv_w = req_tensor(ctx_meta, "sem.conv.weight", err);
    if (!impl_->sem_conv_w) { impl_->reset(); return false; }
    impl_->sem_blocks.resize(2);
    for (size_t b = 0; b < 2; ++b) {
        const std::string bp = "sem.blk." + std::to_string(b);
        auto & blk = impl_->sem_blocks[b];
        for (size_t r = 0; r < 2; ++r) {
            const std::string rp = bp + ".res." + std::to_string(r);
            blk.res[r].conv1_w = req_tensor(ctx_meta, rp + ".conv1.weight", err);
            blk.res[r].conv2_w = req_tensor(ctx_meta, rp + ".conv2.weight", err);
            if (!blk.res[r].conv1_w || !blk.res[r].conv2_w) { impl_->reset(); return false; }
        }
        blk.conv_w = req_tensor(ctx_meta, bp + ".conv.weight", err);
        blk.conv_b = req_tensor(ctx_meta, bp + ".conv.bias", err);
        if (!blk.conv_w || !blk.conv_b) { impl_->reset(); return false; }
    }

    if (impl_->fc_w.empty() || impl_->fc_b.empty() || impl_->rvq[0].embed.empty()) {
        if (err) *err = "Missing fc or rvq weights in HiggsEncoder GGUF";
        impl_->reset();
        return false;
    }

    impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    return impl_->allocr != nullptr;
}

std::vector<int32_t> HiggsCodecEncoder::encode_codes(
    std::span<const float> audio_mono,
    int                    sample_rate,
    int *                  out_n_frames,
    HiggsEncodeStats *     stats) {
    if (!is_loaded()) {
        throw std::runtime_error("HiggsCodecEncoder::encode_codes called before load()");
    }
    if (audio_mono.empty()) {
        if (out_n_frames) *out_n_frames = 0;
        return {};
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Resample to 24 kHz (librosa kaiser_best), raise quiet recordings, pad to whole codec frames (960)
    std::vector<float> wav_24k = (sample_rate == static_cast<int>(impl_->cfg.sample_rate))
        ? std::vector<float>(audio_mono.begin(), audio_mono.end())
        : resample_sinc(audio_mono, sample_rate, static_cast<int>(impl_->cfg.sample_rate), true);
    raise_quiet(wav_24k);

    const size_t hop = impl_->cfg.hop_length;
    const size_t rem = wav_24k.size() % hop;
    if (rem != 0) {
        wav_24k.resize(wav_24k.size() + (hop - rem), 0.0f);
    }

    // 2. Resample 24 kHz -> 16 kHz (torchaudio default Hann sinc) and pad (160, 160) for HuBERT
    std::vector<float> wav_16k = resample_sinc(
        wav_24k, static_cast<int>(impl_->cfg.sample_rate), static_cast<int>(impl_->cfg.semantic_sample_rate), false);
    std::vector<float> wav_16k_pad(wav_16k.size() + 320, 0.0f);
    std::memcpy(wav_16k_pad.data() + 160, wav_16k.data(), wav_16k.size() * sizeof(float));

    const auto t1 = std::chrono::steady_clock::now();

    // 3. Semantic branch (HuBERT + encoder_semantic) -> [768, F_sem]
    int F_sem = 0;
    std::vector<float> e_sem = impl_->run_semantic(wav_16k_pad, F_sem);
    const auto t2 = std::chrono::steady_clock::now();

    // 4. Acoustic branch (DAC encoder) -> [256, F_ac]
    int F_ac = 0;
    std::vector<float> e_ac = impl_->run_acoustic(wav_24k, F_ac);
    const auto t3 = std::chrono::steady_clock::now();

    const int F = std::min(F_sem, F_ac);
    if (out_n_frames) *out_n_frames = F;

    // 5. Fusion fc + 8-stage RVQ -> [8, F]
    std::vector<int32_t> codes = impl_->run_rvq(e_ac, e_sem, F);
    const auto t4 = std::chrono::steady_clock::now();

    if (stats) {
        stats->resample_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->semantic_ms   = std::chrono::duration<double, std::milli>(t2 - t1).count();
        stats->acoustic_ms   = std::chrono::duration<double, std::milli>(t3 - t2).count();
        stats->rvq_ms        = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stats->total_ms      = std::chrono::duration<double, std::milli>(t4 - t0).count();
        stats->n_frames      = F;
        stats->speech_frames = compute_speech_frames(wav_24k, static_cast<int>(impl_->cfg.sample_rate), 25);
    }
    return codes;
}

VoiceProfile HiggsCodecEncoder::enroll(
    std::span<const float> audio_mono,
    int                    sample_rate,
    const std::string &    transcript,
    const std::string &    name,
    const std::string &    language,
    bool                   prepare_transcript,
    HiggsEncodeStats *     stats) {
    HiggsEncodeStats local_stats;
    int n_frames = 0;
    std::vector<int32_t> codes = encode_codes(audio_mono, sample_rate, &n_frames, &local_stats);
    if (stats) *stats = local_stats;

    VoiceProfile vp;
    vp.name          = name.empty() ? "cloned" : name;
    vp.language      = language.empty() ? "en" : language;
    vp.transcript    = prepare_transcript ? TextNormalizer::normalize(transcript, vp.language) : transcript;
    vp.n_codebooks   = static_cast<int>(impl_->cfg.n_codebooks);
    vp.n_frames      = n_frames;
    vp.speech_frames = local_stats.speech_frames > 0 ? local_stats.speech_frames : n_frames;
    vp.codes         = std::move(codes);
    return vp;
}

} // namespace llama_voice
