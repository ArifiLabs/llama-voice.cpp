#include "llama_voice/silero_vad.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llama_voice {

namespace {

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

inline float sigmoid_f(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

bool silero_opt_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char * env = std::getenv("GGML_ARIFI_SILERO_OPT");
        return !(env && std::strcmp(env, "0") == 0);
    }();
    return enabled;
}

// Precomputed 256-point Radix-2 FFT + periodic Hann window (matches Silero v5 stft.basis to 5.96e-8!).
struct Fft256Tables {
    std::array<uint8_t, 256> bitrev{};
    std::array<float, 128>   tw_re{};
    std::array<float, 128>   tw_im{};
    std::array<float, 256>   hann{};

    Fft256Tables() {
        constexpr double kPi = 3.14159265358979323846;
        for (int i = 0; i < 256; ++i) {
            int rev = 0;
            for (int b = 0; b < 8; ++b) rev = (rev << 1) | ((i >> b) & 1);
            bitrev[static_cast<size_t>(i)] = static_cast<uint8_t>(rev);
            hann[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / 256.0));
        }
        for (int k = 0; k < 128; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / 256.0;
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }
};

const Fft256Tables & fft256_tables() noexcept {
    static const Fft256Tables kTables;
    return kTables;
}

inline void rfft256_hann_mag(const float * x256, float * mag129) noexcept {
    const auto & tbl = fft256_tables();
    alignas(64) float re[256];
    alignas(64) float im[256];
    for (int i = 0; i < 256; ++i) {
        const int r = tbl.bitrev[static_cast<size_t>(i)];
        re[i] = x256[r] * tbl.hann[static_cast<size_t>(r)];
        im[i] = 0.0f;
    }
    for (int len = 2; len <= 256; len <<= 1) {
        const int half = len >> 1;
        const int step = 256 / len;
        for (int i = 0; i < 256; i += len) {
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
#if defined(__AVX512F__)
    for (int k = 0; k < 128; k += 16) {
        const __m512 r = _mm512_load_ps(re + k);
        const __m512 m = _mm512_load_ps(im + k);
        _mm512_storeu_ps(mag129 + k, _mm512_sqrt_ps(_mm512_fmadd_ps(r, r, _mm512_mul_ps(m, m))));
    }
    mag129[128] = std::sqrt(re[128] * re[128] + im[128] * im[128]);
#elif defined(__AVX2__)
    for (int k = 0; k < 128; k += 8) {
        const __m256 r = _mm256_load_ps(re + k);
        const __m256 m = _mm256_load_ps(im + k);
        _mm256_storeu_ps(mag129 + k, _mm256_sqrt_ps(_mm256_fmadd_ps(r, r, _mm256_mul_ps(m, m))));
    }
    mag129[128] = std::sqrt(re[128] * re[128] + im[128] * im[128]);
#else
    for (int k = 0; k < 129; ++k) {
        mag129[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
    }
#endif
}

// Time-major [L_in, C_in] -> [L_out, C_out] outer-product SIMD Conv1d (kernel=3, pad=1, ReLU).
// Weight layout w_t is [3, C_in, C_out] where C_out is 64 or 128 -> ZERO horizontal reductions!
void conv1d_k3_relu_tc_opt(
    const float * __restrict in,  int lin, int cin,
    const float * __restrict w_t, const float * __restrict b,
    int cout, int stride,
    float * __restrict out, int lout) noexcept {
    const size_t k_stride = static_cast<size_t>(cin) * static_cast<size_t>(cout);
    for (int t = 0; t < lout; ++t) {
        const int t_in0 = t * stride - 1;
        float * out_t = out + static_cast<size_t>(t) * cout;
#if defined(__AVX512F__)
        const __m512 zero = _mm512_setzero_ps();
        for (int oc = 0; oc < cout; oc += 64) {
            __m512 a0 = _mm512_loadu_ps(b + oc);
            __m512 a1 = _mm512_loadu_ps(b + oc + 16);
            __m512 a2 = _mm512_loadu_ps(b + oc + 32);
            __m512 a3 = _mm512_loadu_ps(b + oc + 48);
            for (int k = 0; k < 3; ++k) {
                const int ti = t_in0 + k;
                if (ti < 0 || ti >= lin) continue;
                const float * in_row = in + static_cast<size_t>(ti) * cin;
                const float * wk_base = w_t + static_cast<size_t>(k) * k_stride + oc;
                for (int ic = 0; ic < cin; ++ic) {
                    const __m512 vx = _mm512_set1_ps(in_row[ic]);
                    const float * wr = wk_base + static_cast<size_t>(ic) * cout;
                    a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wr),      a0);
                    a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wr + 16), a1);
                    a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wr + 32), a2);
                    a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wr + 48), a3);
                }
            }
            _mm512_storeu_ps(out_t + oc,      _mm512_max_ps(a0, zero));
            _mm512_storeu_ps(out_t + oc + 16, _mm512_max_ps(a1, zero));
            _mm512_storeu_ps(out_t + oc + 32, _mm512_max_ps(a2, zero));
            _mm512_storeu_ps(out_t + oc + 48, _mm512_max_ps(a3, zero));
        }
#elif defined(__AVX2__)
        const __m256 zero = _mm256_setzero_ps();
        for (int oc = 0; oc < cout; oc += 32) {
            __m256 a0 = _mm256_loadu_ps(b + oc);
            __m256 a1 = _mm256_loadu_ps(b + oc + 8);
            __m256 a2 = _mm256_loadu_ps(b + oc + 16);
            __m256 a3 = _mm256_loadu_ps(b + oc + 24);
            for (int k = 0; k < 3; ++k) {
                const int ti = t_in0 + k;
                if (ti < 0 || ti >= lin) continue;
                const float * in_row = in + static_cast<size_t>(ti) * cin;
                const float * wk_base = w_t + static_cast<size_t>(k) * k_stride + oc;
                for (int ic = 0; ic < cin; ++ic) {
                    const __m256 vx = _mm256_set1_ps(in_row[ic]);
                    const float * wr = wk_base + static_cast<size_t>(ic) * cout;
                    a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wr),      a0);
                    a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wr + 8),  a1);
                    a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wr + 16), a2);
                    a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wr + 24), a3);
                }
            }
            _mm256_storeu_ps(out_t + oc,      _mm256_max_ps(a0, zero));
            _mm256_storeu_ps(out_t + oc + 8,  _mm256_max_ps(a1, zero));
            _mm256_storeu_ps(out_t + oc + 16, _mm256_max_ps(a2, zero));
            _mm256_storeu_ps(out_t + oc + 24, _mm256_max_ps(a3, zero));
        }
#elif defined(__ARM_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int oc = 0; oc < cout; oc += 16) {
            float32x4_t a0 = vld1q_f32(b + oc);
            float32x4_t a1 = vld1q_f32(b + oc + 4);
            float32x4_t a2 = vld1q_f32(b + oc + 8);
            float32x4_t a3 = vld1q_f32(b + oc + 12);
            for (int k = 0; k < 3; ++k) {
                const int ti = t_in0 + k;
                if (ti < 0 || ti >= lin) continue;
                const float * in_row = in + static_cast<size_t>(ti) * cin;
                const float * wk_base = w_t + static_cast<size_t>(k) * k_stride + oc;
                for (int ic = 0; ic < cin; ++ic) {
                    const float32x4_t vx = vdupq_n_f32(in_row[ic]);
                    const float * wr = wk_base + static_cast<size_t>(ic) * cout;
                    a0 = vmlaq_f32(a0, vx, vld1q_f32(wr));
                    a1 = vmlaq_f32(a1, vx, vld1q_f32(wr + 4));
                    a2 = vmlaq_f32(a2, vx, vld1q_f32(wr + 8));
                    a3 = vmlaq_f32(a3, vx, vld1q_f32(wr + 12));
                }
            }
            vst1q_f32(out_t + oc,      vmaxq_f32(a0, zero));
            vst1q_f32(out_t + oc + 4,  vmaxq_f32(a1, zero));
            vst1q_f32(out_t + oc + 8,  vmaxq_f32(a2, zero));
            vst1q_f32(out_t + oc + 12, vmaxq_f32(a3, zero));
        }
#else
        std::memcpy(out_t, b, static_cast<size_t>(cout) * sizeof(float));
        for (int k = 0; k < 3; ++k) {
            const int ti = t_in0 + k;
            if (ti < 0 || ti >= lin) continue;
            const float * in_row = in + static_cast<size_t>(ti) * cin;
            const float * wk_base = w_t + static_cast<size_t>(k) * k_stride;
            for (int ic = 0; ic < cin; ++ic) {
                const float xv = in_row[ic];
                const float * wr = wk_base + static_cast<size_t>(ic) * cout;
                for (int oc = 0; oc < cout; ++oc) out_t[oc] += xv * wr[oc];
            }
        }
        for (int oc = 0; oc < cout; ++oc) {
            if (out_t[oc] < 0.0f) out_t[oc] = 0.0f;
        }
#endif
    }
}

// Outer-product SIMD LSTM gate matvec: gates[512] = rb[512] + e3[128] * W_ih_t[128, 512] + h[128] * W_hh_t[128, 512].
// ZERO horizontal reductions!
void lstm_gates_gemv_opt(
    const float * __restrict e3,
    const float * __restrict h_in,
    const float * __restrict w_ih_t, // [128, 512]
    const float * __restrict w_hh_t, // [128, 512]
    const float * __restrict rb,     // [512]
    float *       __restrict gates) noexcept {
#if defined(__AVX512F__)
    for (int g = 0; g < 512; g += 128) {
        __m512 a0 = _mm512_loadu_ps(rb + g +   0);
        __m512 a1 = _mm512_loadu_ps(rb + g +  16);
        __m512 a2 = _mm512_loadu_ps(rb + g +  32);
        __m512 a3 = _mm512_loadu_ps(rb + g +  48);
        __m512 a4 = _mm512_loadu_ps(rb + g +  64);
        __m512 a5 = _mm512_loadu_ps(rb + g +  80);
        __m512 a6 = _mm512_loadu_ps(rb + g +  96);
        __m512 a7 = _mm512_loadu_ps(rb + g + 112);
        for (int k = 0; k < 128; ++k) {
            const __m512 vx = _mm512_set1_ps(e3[k]);
            const __m512 vh = _mm512_set1_ps(h_in[k]);
            const float * wi = w_ih_t + static_cast<size_t>(k) * 512 + g;
            const float * wh = w_hh_t + static_cast<size_t>(k) * 512 + g;
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +   0), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +   0), a0));
            a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  16), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  16), a1));
            a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  32), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  32), a2));
            a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  48), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  48), a3));
            a4 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  64), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  64), a4));
            a5 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  80), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  80), a5));
            a6 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi +  96), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh +  96), a6));
            a7 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(wi + 112), _mm512_fmadd_ps(vh, _mm512_loadu_ps(wh + 112), a7));
        }
        _mm512_storeu_ps(gates + g +   0, a0);
        _mm512_storeu_ps(gates + g +  16, a1);
        _mm512_storeu_ps(gates + g +  32, a2);
        _mm512_storeu_ps(gates + g +  48, a3);
        _mm512_storeu_ps(gates + g +  64, a4);
        _mm512_storeu_ps(gates + g +  80, a5);
        _mm512_storeu_ps(gates + g +  96, a6);
        _mm512_storeu_ps(gates + g + 112, a7);
    }
#elif defined(__AVX2__)
    for (int g = 0; g < 512; g += 64) {
        __m256 a0 = _mm256_loadu_ps(rb + g +  0), a1 = _mm256_loadu_ps(rb + g +  8);
        __m256 a2 = _mm256_loadu_ps(rb + g + 16), a3 = _mm256_loadu_ps(rb + g + 24);
        __m256 a4 = _mm256_loadu_ps(rb + g + 32), a5 = _mm256_loadu_ps(rb + g + 40);
        __m256 a6 = _mm256_loadu_ps(rb + g + 48), a7 = _mm256_loadu_ps(rb + g + 56);
        for (int k = 0; k < 128; ++k) {
            const __m256 vx = _mm256_set1_ps(e3[k]);
            const __m256 vh = _mm256_set1_ps(h_in[k]);
            const float * wi = w_ih_t + static_cast<size_t>(k) * 512 + g;
            const float * wh = w_hh_t + static_cast<size_t>(k) * 512 + g;
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi +  0), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh +  0), a0));
            a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi +  8), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh +  8), a1));
            a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 16), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 16), a2));
            a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 24), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 24), a3));
            a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 32), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 32), a4));
            a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 40), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 40), a5));
            a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 48), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 48), a6));
            a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wi + 56), _mm256_fmadd_ps(vh, _mm256_loadu_ps(wh + 56), a7));
        }
        _mm256_storeu_ps(gates + g +  0, a0); _mm256_storeu_ps(gates + g +  8, a1);
        _mm256_storeu_ps(gates + g + 16, a2); _mm256_storeu_ps(gates + g + 24, a3);
        _mm256_storeu_ps(gates + g + 32, a4); _mm256_storeu_ps(gates + g + 40, a5);
        _mm256_storeu_ps(gates + g + 48, a6); _mm256_storeu_ps(gates + g + 56, a7);
    }
#elif defined(__ARM_NEON)
    for (int g = 0; g < 512; g += 16) {
        float32x4_t a0 = vld1q_f32(rb + g),      a1 = vld1q_f32(rb + g + 4);
        float32x4_t a2 = vld1q_f32(rb + g + 8),  a3 = vld1q_f32(rb + g + 12);
        for (int k = 0; k < 128; ++k) {
            const float32x4_t vx = vdupq_n_f32(e3[k]);
            const float32x4_t vh = vdupq_n_f32(h_in[k]);
            const float * wi = w_ih_t + static_cast<size_t>(k) * 512 + g;
            const float * wh = w_hh_t + static_cast<size_t>(k) * 512 + g;
            a0 = vmlaq_f32(vmlaq_f32(a0, vh, vld1q_f32(wh)),      vx, vld1q_f32(wi));
            a1 = vmlaq_f32(vmlaq_f32(a1, vh, vld1q_f32(wh + 4)),  vx, vld1q_f32(wi + 4));
            a2 = vmlaq_f32(vmlaq_f32(a2, vh, vld1q_f32(wh + 8)),  vx, vld1q_f32(wi + 8));
            a3 = vmlaq_f32(vmlaq_f32(a3, vh, vld1q_f32(wh + 12)), vx, vld1q_f32(wi + 12));
        }
        vst1q_f32(gates + g, a0); vst1q_f32(gates + g + 4, a1);
        vst1q_f32(gates + g + 8, a2); vst1q_f32(gates + g + 12, a3);
    }
#else
    std::memcpy(gates, rb, 512 * sizeof(float));
    for (int k = 0; k < 128; ++k) {
        const float xv = e3[k], hv = h_in[k];
        const float * wi = w_ih_t + static_cast<size_t>(k) * 512;
        const float * wh = w_hh_t + static_cast<size_t>(k) * 512;
        for (int g = 0; g < 512; ++g) gates[g] += xv * wi[g] + hv * wh[g];
    }
#endif
}

// Conv1d over [C_in, L_in] -> [C_out, L_out] with kernel=3, pad=1, stride=stride + ReLU.
void conv1d_k3_relu(
    const float * in,  int cin,  int lin,
    const float * w,   const float * b,
    int cout, int stride,
    float * out, int lout) noexcept {
    for (int oc = 0; oc < cout; ++oc) {
        const float bias = b[oc];
        const float * w_oc = w + static_cast<size_t>(oc) * cin * 3;
        float * out_oc = out + static_cast<size_t>(oc) * lout;
        for (int t = 0; t < lout; ++t) {
            const int t_in0 = t * stride - 1;
            float acc = bias;
            for (int ic = 0; ic < cin; ++ic) {
                const float * in_ic = in + static_cast<size_t>(ic) * lin;
                const float * wk = w_oc + static_cast<size_t>(ic) * 3;
                if (t_in0 >= 0 && t_in0 < lin)             acc += wk[0] * in_ic[t_in0];
                if (t_in0 + 1 >= 0 && t_in0 + 1 < lin)     acc += wk[1] * in_ic[t_in0 + 1];
                if (t_in0 + 2 >= 0 && t_in0 + 2 < lin)     acc += wk[2] * in_ic[t_in0 + 2];
            }
            out_oc[t] = acc > 0.0f ? acc : 0.0f;
        }
    }
}

} // namespace

struct SileroVadModel::Impl {
    bool loaded = false;

    std::vector<float> stft_basis; // [258, 256]
    std::vector<float> enc0_w, enc0_b; // [128, 129, 3], [128]
    std::vector<float> enc1_w, enc1_b; // [64, 128, 3],  [64]
    std::vector<float> enc2_w, enc2_b; // [64, 64, 3],   [64]
    std::vector<float> enc3_w, enc3_b; // [128, 64, 3],  [128]
    std::vector<float> rnn_w_ih;       // [512, 128]
    std::vector<float> rnn_w_hh;       // [512, 128]
    std::vector<float> rnn_b;          // [512] = bias_ih + bias_hh pre-summed
    std::vector<float> dec_w;          // [128]
    float              dec_b = 0.0f;

    // Transposed SIMD weight layouts + verified FFT STFT fast-path (prepared once at load())
    bool               stft_is_hann_fft = false;
    std::vector<float> enc0_wt; // [3, 129, 128]
    std::vector<float> enc1_wt; // [3, 128, 64]
    std::vector<float> enc2_wt; // [3, 64, 64]
    std::vector<float> enc3_wt; // [3, 64, 128]
    std::vector<float> rnn_w_ih_t; // [128, 512]
    std::vector<float> rnn_w_hh_t; // [128, 512]

    void clear() {
        loaded = false;
        stft_is_hann_fft = false;
        stft_basis.clear();
        enc0_w.clear(); enc0_b.clear(); enc0_wt.clear();
        enc1_w.clear(); enc1_b.clear(); enc1_wt.clear();
        enc2_w.clear(); enc2_b.clear(); enc2_wt.clear();
        enc3_w.clear(); enc3_b.clear(); enc3_wt.clear();
        rnn_w_ih.clear(); rnn_w_hh.clear(); rnn_b.clear();
        rnn_w_ih_t.clear(); rnn_w_hh_t.clear();
        dec_w.clear();
        dec_b = 0.0f;
    }
};

SileroVadModel::SileroVadModel() : impl_(std::make_unique<Impl>()) {}
SileroVadModel::~SileroVadModel() = default;
SileroVadModel::SileroVadModel(SileroVadModel &&) noexcept = default;
SileroVadModel & SileroVadModel::operator=(SileroVadModel &&) noexcept = default;

bool SileroVadModel::is_loaded() const noexcept {
    return impl_ && impl_->loaded;
}

void SileroVadModel::unload() {
    if (impl_) impl_->clear();
}

bool SileroVadModel::load(const std::string & gguf_path, std::string * err) {
    impl_->clear();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams{true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gctx || !meta_ctx) {
        if (err) *err = "Failed to open Silero VAD GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        return false;
    }

    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) {
        if (err) *err = "Failed to open Silero VAD file stream: " + gguf_path;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gctx);

    auto read_vec = [&](const char * name, std::vector<float> & dst, size_t expected) -> bool {
        const int64_t tid = gguf_find_tensor(gctx, name);
        if (tid < 0) {
            if (err) *err = std::string("Missing Silero VAD tensor: ") + name;
            return false;
        }
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t || t->type != GGML_TYPE_F32) {
            if (err) *err = std::string("Invalid dtype for Silero VAD tensor: ") + name;
            return false;
        }
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        if (expected > 0 && n != expected) {
            if (err) *err = std::string("Shape mismatch for Silero VAD tensor: ") + name;
            return false;
        }
        dst.resize(n);
        const size_t off = data_off + gguf_get_tensor_offset(gctx, tid);
        f.seekg(static_cast<std::streamoff>(off));
        if (!f.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
            if (err) *err = std::string("Short read for Silero VAD tensor: ") + name;
            return false;
        }
        return true;
    };

    std::vector<float> b_ih, b_hh, dec_b_vec;
    const bool ok =
        read_vec("stft.basis", impl_->stft_basis, 258 * 256) &&
        read_vec("enc.0.w",    impl_->enc0_w,     128 * 129 * 3) &&
        read_vec("enc.0.b",    impl_->enc0_b,     128) &&
        read_vec("enc.1.w",    impl_->enc1_w,     64 * 128 * 3) &&
        read_vec("enc.1.b",    impl_->enc1_b,     64) &&
        read_vec("enc.2.w",    impl_->enc2_w,     64 * 64 * 3) &&
        read_vec("enc.2.b",    impl_->enc2_b,     64) &&
        read_vec("enc.3.w",    impl_->enc3_w,     128 * 64 * 3) &&
        read_vec("enc.3.b",    impl_->enc3_b,     128) &&
        read_vec("rnn.w_ih",   impl_->rnn_w_ih,   512 * 128) &&
        read_vec("rnn.w_hh",   impl_->rnn_w_hh,   512 * 128) &&
        read_vec("rnn.b_ih",   b_ih,              512) &&
        read_vec("rnn.b_hh",   b_hh,              512) &&
        read_vec("dec.w",      impl_->dec_w,      128) &&
        read_vec("dec.b",      dec_b_vec,         1);

    gguf_free(gctx);
    ggml_free(meta_ctx);
    if (!ok) {
        impl_->clear();
        return false;
    }

    impl_->rnn_b.resize(512);
    for (int i = 0; i < 512; ++i) impl_->rnn_b[static_cast<size_t>(i)] = b_ih[static_cast<size_t>(i)] + b_hh[static_cast<size_t>(i)];
    impl_->dec_b = dec_b_vec[0];

    // Auto-verify whether stft.basis is an exact periodic Hann-windowed 256-pt DFT (< 1e-5 max err)
    {
        constexpr double kPi = 3.14159265358979323846;
        const auto & tbl = fft256_tables();
        float max_err = 0.0f;
        for (int k = 0; k < 129; ++k) {
            for (int n = 0; n < 256; ++n) {
                const double ang = 2.0 * kPi * static_cast<double>(k * n) / 256.0;
                const float ref_re = static_cast<float>(std::cos(ang)) * tbl.hann[static_cast<size_t>(n)];
                const float ref_im = static_cast<float>(-std::sin(ang)) * tbl.hann[static_cast<size_t>(n)];
                const float e_re = std::fabs(impl_->stft_basis[static_cast<size_t>(k) * 256 + n] - ref_re);
                const float e_im = std::fabs(impl_->stft_basis[static_cast<size_t>(129 + k) * 256 + n] - ref_im);
                if (e_re > max_err) max_err = e_re;
                if (e_im > max_err) max_err = e_im;
            }
        }
        impl_->stft_is_hann_fft = (max_err < 1e-5f);
    }

    // Transpose Conv1d weights [cout, cin, 3] -> [3, cin, cout] for zero-hsum outer-product SIMD
    auto transpose_conv_k3 = [](const std::vector<float> & src, int cout, int cin, std::vector<float> & dst) {
        dst.resize(static_cast<size_t>(3) * cin * cout);
        for (int oc = 0; oc < cout; ++oc) {
            for (int ic = 0; ic < cin; ++ic) {
                const size_t s = (static_cast<size_t>(oc) * cin + ic) * 3;
                dst[(static_cast<size_t>(0) * cin + ic) * cout + oc] = src[s + 0];
                dst[(static_cast<size_t>(1) * cin + ic) * cout + oc] = src[s + 1];
                dst[(static_cast<size_t>(2) * cin + ic) * cout + oc] = src[s + 2];
            }
        }
    };
    transpose_conv_k3(impl_->enc0_w, 128, 129, impl_->enc0_wt);
    transpose_conv_k3(impl_->enc1_w,  64, 128, impl_->enc1_wt);
    transpose_conv_k3(impl_->enc2_w,  64,  64, impl_->enc2_wt);
    transpose_conv_k3(impl_->enc3_w, 128,  64, impl_->enc3_wt);

    // Transpose LSTM weights [512, 128] -> [128, 512] for zero-hsum outer-product SIMD
    impl_->rnn_w_ih_t.resize(128 * 512);
    impl_->rnn_w_hh_t.resize(128 * 512);
    for (int g = 0; g < 512; ++g) {
        for (int k = 0; k < 128; ++k) {
            impl_->rnn_w_ih_t[static_cast<size_t>(k) * 512 + g] = impl_->rnn_w_ih[static_cast<size_t>(g) * 128 + k];
            impl_->rnn_w_hh_t[static_cast<size_t>(k) * 512 + g] = impl_->rnn_w_hh[static_cast<size_t>(g) * 128 + k];
        }
    }

    impl_->loaded = true;
    return true;
}

float SileroVadModel::process_chunk(std::span<const float> chunk_512, State & state) const {
    if (!is_loaded() || chunk_512.empty()) return 0.0f;

    // 1. Prepend 64-sample context + 512 samples = 576 samples, then right-reflect pad 64 -> 640 samples
    alignas(64) float x[640];
    std::memcpy(x, state.context.data(), kContextSamples * sizeof(float));
    const size_t n_copy = std::min<size_t>(kWindowSamples, chunk_512.size());
    std::memcpy(x + kContextSamples, chunk_512.data(), n_copy * sizeof(float));
    if (n_copy < kWindowSamples) {
        std::memset(x + kContextSamples + n_copy, 0, (kWindowSamples - n_copy) * sizeof(float));
    }
    // Update context for next step = last 64 samples of [0..575]
    std::memcpy(state.context.data(), x + kWindowSamples, kContextSamples * sizeof(float));

    // ONNX reflect pad [0, 64] on 576-sample sequence: x[576 + i] = x[574 - i]
    for (int i = 0; i < 64; ++i) {
        x[576 + i] = x[574 - i];
    }

    // 2-4. Fast zero-loss SIMD path (exact 256-pt Radix-2 FFT + zero-hsum outer-product Conv1d & LSTM)
    alignas(64) float gates[512];
    if (silero_opt_enabled()) {
        alignas(64) float stft_tc[4 * 129];
        if (impl_->stft_is_hann_fft) {
            for (int f = 0; f < 4; ++f) {
                rfft256_hann_mag(x + f * 128, stft_tc + f * 129);
            }
        } else {
            const float * basis = impl_->stft_basis.data();
            for (int f = 0; f < 4; ++f) {
                const float * xf = x + f * 128;
                float * dst = stft_tc + f * 129;
                for (int k = 0; k < 129; ++k) {
                    const float re = dot_f32(basis + static_cast<size_t>(k) * 256, xf, 256);
                    const float im = dot_f32(basis + static_cast<size_t>(129 + k) * 256, xf, 256);
                    dst[k] = std::sqrt(re * re + im * im);
                }
            }
        }
        alignas(64) float e0[4 * 128];
        alignas(64) float e1[2 * 64];
        alignas(64) float e2[1 * 64];
        alignas(64) float e3[1 * 128];
        conv1d_k3_relu_tc_opt(stft_tc, 4, 129, impl_->enc0_wt.data(), impl_->enc0_b.data(), 128, 1, e0, 4);
        conv1d_k3_relu_tc_opt(e0,      4, 128, impl_->enc1_wt.data(), impl_->enc1_b.data(),  64, 2, e1, 2);
        conv1d_k3_relu_tc_opt(e1,      2,  64, impl_->enc2_wt.data(), impl_->enc2_b.data(),  64, 2, e2, 1);
        conv1d_k3_relu_tc_opt(e2,      1,  64, impl_->enc3_wt.data(), impl_->enc3_b.data(), 128, 1, e3, 1);
        lstm_gates_gemv_opt(e3, state.h.data(), impl_->rnn_w_ih_t.data(), impl_->rnn_w_hh_t.data(), impl_->rnn_b.data(), gates);
    } else {
        // Reference scalar-Conv1d + DFT-matrix path (kill-switch GGML_ARIFI_SILERO_OPT=0)
        alignas(64) float stft_mag[129 * 4];
        const float * basis = impl_->stft_basis.data();
        for (int f = 0; f < 4; ++f) {
            const float * xf = x + f * 128;
            for (int k = 0; k < 129; ++k) {
                const float re = dot_f32(basis + static_cast<size_t>(k) * 256, xf, 256);
                const float im = dot_f32(basis + static_cast<size_t>(129 + k) * 256, xf, 256);
                stft_mag[k * 4 + f] = std::sqrt(re * re + im * im);
            }
        }
        alignas(64) float e0[128 * 4];
        alignas(64) float e1[64 * 2];
        alignas(64) float e2[64 * 1];
        alignas(64) float e3[128 * 1];
        conv1d_k3_relu(stft_mag, 129, 4, impl_->enc0_w.data(), impl_->enc0_b.data(), 128, 1, e0, 4);
        conv1d_k3_relu(e0,       128, 4, impl_->enc1_w.data(), impl_->enc1_b.data(),  64, 2, e1, 2);
        conv1d_k3_relu(e1,        64, 2, impl_->enc2_w.data(), impl_->enc2_b.data(),  64, 2, e2, 1);
        conv1d_k3_relu(e2,        64, 1, impl_->enc3_w.data(), impl_->enc3_b.data(), 128, 1, e3, 1);
        const float * w_ih = impl_->rnn_w_ih.data();
        const float * w_hh = impl_->rnn_w_hh.data();
        const float * rb   = impl_->rnn_b.data();
        const float * h_in = state.h.data();
        for (int g = 0; g < 512; ++g) {
            const size_t off = static_cast<size_t>(g) * 128;
            gates[g] = rb[g] + dot_f32(w_ih + off, e3, 128) + dot_f32(w_hh + off, h_in, 128);
        }
    }

    alignas(64) float h_relu[128];
    for (int i = 0; i < 128; ++i) {
        const float gi = sigmoid_f(gates[i]);
        const float gf = sigmoid_f(gates[128 + i]);
        const float gg = std::tanh(gates[256 + i]);
        const float go = sigmoid_f(gates[384 + i]);
        const float cn = gf * state.c[static_cast<size_t>(i)] + gi * gg;
        const float hn = go * std::tanh(cn);
        state.c[static_cast<size_t>(i)] = cn;
        state.h[static_cast<size_t>(i)] = hn;
        h_relu[i] = hn > 0.0f ? hn : 0.0f;
    }

    // 5. Decoder 1x1 Conv + Sigmoid -> speech probability
    const float logit = impl_->dec_b + dot_f32(impl_->dec_w.data(), h_relu, 128);
    return sigmoid_f(logit);
}

std::vector<float> SileroVadModel::process_stream(std::span<const float> audio_16k, State & state) const {
    std::vector<float> probs;
    if (!is_loaded()) return probs;
    const size_t n_chunks = audio_16k.size() / kWindowSamples;
    probs.reserve(n_chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        probs.push_back(process_chunk(audio_16k.subspan(i * kWindowSamples, kWindowSamples), state));
    }
    return probs;
}

} // namespace llama_voice
