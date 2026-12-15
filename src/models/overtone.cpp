#include "llama_voice/overtone.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi       = 3.14159265358979323846;
constexpr float  kSqrt2Inv = 0.70710678118654752440f;

inline uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def) {
    const int64_t idx = gguf_find_key(ctx, key);
    return idx < 0 ? def : gguf_get_val_u32(ctx, idx);
}

inline std::string get_str_kv(const gguf_context * ctx, const char * key, const char * def) {
    const int64_t idx = gguf_find_key(ctx, key);
    return idx < 0 ? std::string(def) : std::string(gguf_get_val_str(ctx, idx));
}

// Precomputed half-size real-FFT plan (M = N/2 complex radix-2 FFT + unpack/pack tables).
struct RealFftPlan {
    int n    = 0;
    int half = 0;
    std::vector<int>   bitrev;
    std::vector<float> tw_re;
    std::vector<float> tw_im;
    std::vector<float> unpack_re;
    std::vector<float> unpack_im;

    void init(int n_fft) {
        n    = n_fft;
        half = n_fft / 2;
        bitrev.assign(static_cast<size_t>(half), 0);
        int bits = 0;
        while ((1 << bits) < half) ++bits;
        for (int i = 0; i < half; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) r = (r << 1) | ((i >> b) & 1);
            bitrev[static_cast<size_t>(i)] = r;
        }
        tw_re.resize(static_cast<size_t>(half / 2));
        tw_im.resize(static_cast<size_t>(half / 2));
        for (int k = 0; k < half / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(half);
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
        unpack_re.resize(static_cast<size_t>(half / 2 + 1));
        unpack_im.resize(static_cast<size_t>(half / 2 + 1));
        for (int k = 0; k <= half / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
            unpack_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            unpack_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }

    void cfft_half(float * re, float * im, bool inverse) const {
        const int M = half;
        for (int len = 2; len <= M; len <<= 1) {
            const int h    = len >> 1;
            const int step = M / len;
            for (int i = 0; i < M; i += len) {
                for (int j = 0; j < h; ++j) {
                    const int ti = j * step;
                    const float wr = tw_re[static_cast<size_t>(ti)];
                    const float wi = inverse ? -tw_im[static_cast<size_t>(ti)] : tw_im[static_cast<size_t>(ti)];
                    const float ur = re[i + j];
                    const float ui = im[i + j];
                    const float vr = re[i + j + h] * wr - im[i + j + h] * wi;
                    const float vi = re[i + j + h] * wi + im[i + j + h] * wr;
                    re[i + j]     = ur + vr;
                    im[i + j]     = ui + vi;
                    re[i + j + h] = ur - vr;
                    im[i + j + h] = ui - vi;
                }
            }
        }
    }

    void rfft(const float * x, float * out_re, float * out_im, float * z_re, float * z_im) const {
        const int M = half;
        for (int m = 0; m < M; ++m) {
            const int r = bitrev[static_cast<size_t>(m)];
            z_re[r] = x[2 * m];
            z_im[r] = x[2 * m + 1];
        }
        cfft_half(z_re, z_im, false);

        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0f;
        out_re[M] = z_re[0] - z_im[0];
        out_im[M] = 0.0f;

        const int q = M / 2;
        for (int k = 1; k < q; ++k) {
            const int mk = M - k;
            const float zr1 = z_re[k],  zi1 = z_im[k];
            const float zr2 = z_re[mk], zi2 = z_im[mk];
            const float ar  = 0.5f * (zr1 + zr2);
            const float ai  = 0.5f * (zi1 - zi2);
            const float br  = 0.5f * (zi1 + zi2);
            const float bi  = -0.5f * (zr1 - zr2);
            const float wr  = unpack_re[static_cast<size_t>(k)];
            const float wi  = unpack_im[static_cast<size_t>(k)];
            const float wbr = wr * br - wi * bi;
            const float wbi = wr * bi + wi * br;
            out_re[k]  = ar + wbr;
            out_im[k]  = ai + wbi;
            out_re[mk] = ar - wbr;
            out_im[mk] = wbi - ai;
        }
        out_re[q] =  z_re[q];
        out_im[q] = -z_im[q];
    }

    void irfft(const float * in_re, const float * in_im, float * out_x, float * z_re, float * z_im) const {
        const int M = half;
        const float z0r = 0.5f * (in_re[0] + in_re[M]);
        const float z0i = 0.5f * (in_re[0] - in_re[M]);
        z_re[bitrev[0]] = z0r;
        z_im[bitrev[0]] = z0i;

        const int q = M / 2;
        for (int k = 1; k < q; ++k) {
            const int mk = M - k;
            const float xr1 = in_re[k],  xi1 = in_im[k];
            const float xr2 = in_re[mk], xi2 = in_im[mk];
            const float er  = 0.5f * (xr1 + xr2);
            const float ei  = 0.5f * (xi1 - xi2);
            const float dr  = 0.5f * (xr1 - xr2);
            const float di  = 0.5f * (xi1 + xi2);
            const float cr  = unpack_re[static_cast<size_t>(k)];
            const float ns  = unpack_im[static_cast<size_t>(k)];
            const float or_ = dr * ns - di * cr;
            const float oi_ = dr * cr + di * ns;
            const int rk  = bitrev[static_cast<size_t>(k)];
            const int rmk = bitrev[static_cast<size_t>(mk)];
            z_re[rk]  = er + or_;
            z_im[rk]  = ei + oi_;
            z_re[rmk] = er - or_;
            z_im[rmk] = oi_ - ei;
        }
        const int rq = bitrev[static_cast<size_t>(q)];
        z_re[rq] =  in_re[q];
        z_im[rq] = -in_im[q];

        cfft_half(z_re, z_im, true);
        const float inv_m = 1.0f / static_cast<float>(M);
        for (int m = 0; m < M; ++m) {
            out_x[2 * m]     = z_re[m] * inv_m;
            out_x[2 * m + 1] = z_im[m] * inv_m;
        }
    }
};

// Reflect-index helper matching PyTorch pad_mode="reflect" (does not repeat boundary elements).
inline size_t reflect_index(int64_t idx, size_t n) {
    if (n <= 1) return 0;
    const int64_t period = 2 * static_cast<int64_t>(n - 1);
    int64_t r = idx % period;
    if (r < 0) r += period;
    if (r >= static_cast<int64_t>(n)) r = period - r;
    return static_cast<size_t>(r);
}

// High-quality Hann-windowed 24-tap sinc resampler (polyphase fast-path for integer ratios).
std::vector<float> resample_to_48k(std::span<const float> in, uint32_t in_sr, uint32_t out_sr) {
    if (in.empty() || in_sr == out_sr) {
        return std::vector<float>(in.begin(), in.end());
    }
    const double ratio = static_cast<double>(out_sr) / static_cast<double>(in_sr);
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(in.size()) * ratio));
    std::vector<float> out(out_n, 0.0f);
    const double cutoff = std::min(1.0, ratio) * 0.96;
    constexpr int kHalf = 12;
    if (out_sr % in_sr == 0 && (out_sr / in_sr) <= 8) {
        const int up = static_cast<int>(out_sr / in_sr);
        constexpr int kTaps = 2 * kHalf;
        std::vector<float> taps(static_cast<size_t>(up * kTaps), 0.0f);
        for (int p = 0; p < up; ++p) {
            const double frac = static_cast<double>(p) / static_cast<double>(up);
            double wsum = 0.0;
            for (int t = 0; t < kTaps; ++t) {
                const int k = -kHalf + 1 + t;
                const double d = frac - static_cast<double>(k);
                const double x = d * cutoff;
                const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
                const double win  = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalf)));
                const double w    = sinc * win * cutoff;
                taps[static_cast<size_t>(p * kTaps + t)] = static_cast<float>(w);
                wsum += w;
            }
            const float inv = wsum > 1e-9 ? static_cast<float>(1.0 / wsum) : 1.0f;
            for (int t = 0; t < kTaps; ++t) taps[static_cast<size_t>(p * kTaps + t)] *= inv;
        }
        const int n_in = static_cast<int>(in.size());
        for (size_t i = 0; i < out_n; ++i) {
            const int center = static_cast<int>(i / static_cast<size_t>(up));
            const int p      = static_cast<int>(i % static_cast<size_t>(up));
            const float * kt = taps.data() + static_cast<size_t>(p * kTaps);
            if (center - kHalf + 1 >= 0 && center + kHalf < n_in) {
                float acc = 0.0f;
                const float * sp = in.data() + static_cast<size_t>(center - kHalf + 1);
                for (int t = 0; t < kTaps; ++t) acc += sp[t] * kt[t];
                out[i] = acc;
            } else {
                float acc = 0.0f, wsum = 0.0f;
                for (int t = 0; t < kTaps; ++t) {
                    const int idx = center - kHalf + 1 + t;
                    if (idx >= 0 && idx < n_in) {
                        acc  += in[static_cast<size_t>(idx)] * kt[t];
                        wsum += kt[t];
                    }
                }
                out[i] = wsum > 1e-9f ? acc / wsum : 0.0f;
            }
        }
        return out;
    }

    const int n_in = static_cast<int>(in.size());
    for (size_t i = 0; i < out_n; ++i) {
        const double src_pos = static_cast<double>(i) / ratio;
        const int center     = static_cast<int>(std::floor(src_pos));
        double acc = 0.0, wsum = 0.0;
        for (int k = -kHalf + 1; k <= kHalf; ++k) {
            const int idx = center + k;
            if (idx < 0 || idx >= n_in) continue;
            const double d = src_pos - static_cast<double>(idx);
            const double x = d * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double win  = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalf)));
            const double w    = sinc * win * cutoff;
            acc  += static_cast<double>(in[static_cast<size_t>(idx)]) * w;
            wsum += w;
        }
        out[i] = wsum > 1e-9 ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

struct Conv2dWeights {
    ggml_tensor * w = nullptr; // [KW, KH, IC, OC]
    ggml_tensor * b = nullptr; // [OC]
};

struct FiLMResWeights {
    ggml_tensor * norm1_w = nullptr;
    ggml_tensor * norm1_b = nullptr;
    Conv2dWeights conv1;
    ggml_tensor * norm2_w = nullptr;
    ggml_tensor * norm2_b = nullptr;
    Conv2dWeights conv2;
    ggml_tensor * film_w  = nullptr; // [t_emb_dim, out_ch * 2]
    ggml_tensor * film_b  = nullptr; // [out_ch * 2]
    Conv2dWeights skip;              // optional 1x1 conv when in_ch != out_ch
};

struct AxialDiTWeights {
    ggml_tensor * ada_w     = nullptr; // [t_emb_dim, dim * 9]
    ggml_tensor * ada_b     = nullptr; // [dim * 9]
    ggml_tensor * af_qkv_w  = nullptr;
    ggml_tensor * af_qn_w   = nullptr;
    ggml_tensor * af_kn_w   = nullptr;
    ggml_tensor * af_proj_w = nullptr;
    ggml_tensor * at_qkv_w  = nullptr;
    ggml_tensor * at_qn_w   = nullptr;
    ggml_tensor * at_kn_w   = nullptr;
    ggml_tensor * at_proj_w = nullptr;
    ggml_tensor * mlp_w12_w = nullptr; // legacy [dim, ffn_dim * 2]
    ggml_tensor * mlp_w1_w  = nullptr; // split gate [dim, ffn_dim] (enables Vulkan MUL_MAT_GATE_UP_SWIGLU)
    ggml_tensor * mlp_w2_w  = nullptr; // split up   [dim, ffn_dim]
    ggml_tensor * mlp_w3_w  = nullptr; // [ffn_dim, dim]
};

struct CachedGraph {
    int                   T        = 0;
    ggml_context *        ctx      = nullptr;
    std::vector<uint8_t>  ctx_buf;
    ggml_cgraph *         gf       = nullptr;
    ggml_tensor *         t_xt     = nullptr;
    ggml_tensor *         t_y      = nullptr;
    ggml_tensor *         t_sincos = nullptr;
    ggml_tensor *         t_pos    = nullptr;
    ggml_tensor *         t_one    = nullptr;
    ggml_tensor *         t_out    = nullptr;

    void reset() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        ctx_buf.clear();
        gf       = nullptr;
        t_xt     = nullptr;
        t_y      = nullptr;
        t_sincos = nullptr;
        t_pos    = nullptr;
        t_one    = nullptr;
        t_out    = nullptr;
        T        = 0;
    }
    ~CachedGraph() { reset(); }
};

} // namespace

struct OvertoneModel::Impl {
    OvertoneConfig        cfg;
    std::string           backend_name_str;
    ggml_backend_t        backend        = nullptr;
    bool                  owns_backend   = false;
    bool                  use_vulkan     = false;
    bool                  use_conv_direct = true;
    ggml_context *        w_ctx          = nullptr;
    ggml_backend_buffer_t w_buf          = nullptr;
    ggml_gallocr_t        allocr         = nullptr;
    ggml_gallocr_t        shared_allocr  = nullptr;
    size_t                total_w_bytes  = 0;
    int                   cpu_threads    = 4;

    RealFftPlan           fft_plan;
    std::vector<float>    hann_win;   // [2048] periodic Hann window
    std::vector<float>    sigma_env;  // [1024] frequency-decaying prior envelope

    // Model weights
    ggml_tensor * t_mlp0_w = nullptr;
    ggml_tensor * t_mlp0_b = nullptr;
    ggml_tensor * t_mlp2_w = nullptr;
    ggml_tensor * t_mlp2_b = nullptr;

    Conv2dWeights stem;
    // Base variant blocks
    FiLMResWeights enc1a, enc1b, enc2a, enc2b;
    Conv2dWeights  down1, down_low, down_hi;
    Conv2dWeights  up_low, up_hi, up1;
    FiLMResWeights dec2a, dec2b, dec1a, dec1b;
    // Small variant blocks
    FiLMResWeights s_enc1, s_enc2, s_enc3;
    Conv2dWeights  s_down1, s_down2, s_down3;
    Conv2dWeights  s_up3, s_up2, s_up1;
    FiLMResWeights s_dec3, s_dec2, s_dec1;

    ggml_tensor * freq_pos   = nullptr; // [dim, K]
    std::vector<AxialDiTWeights> blocks;
    ggml_tensor * bot_norm_w = nullptr;
    ggml_tensor * bot_norm_b = nullptr;

    ggml_tensor * head_norm_w = nullptr;
    ggml_tensor * head_norm_b = nullptr;
    Conv2dWeights head;
    Conv2dWeights gate_head; // base only (use_gate)

    CachedGraph   graph;

    ~Impl() { unload(); }

    void unload() {
        graph.reset();
        if (allocr) {
            ggml_gallocr_free(allocr);
            allocr = nullptr;
        }
        shared_allocr = nullptr;
        if (w_buf) {
            ggml_backend_buffer_free(w_buf);
            w_buf = nullptr;
        }
        if (w_ctx) {
            ggml_free(w_ctx);
            w_ctx = nullptr;
        }
        if (backend && owns_backend) {
            ggml_backend_free(backend);
        }
        backend      = nullptr;
        owns_backend = false;
        total_w_bytes = 0;
        blocks.clear();
    }

    ggml_gallocr_t active_allocr() const noexcept {
        return shared_allocr ? shared_allocr : allocr;
    }

    ggml_tensor * conv2d_bias(
        ggml_context * ctx,
        ggml_tensor *  x,
        const Conv2dWeights & c,
        int s0, int s1, int p0, int p1,
        std::vector<ggml_tensor *> & pre_nodes) const
    {
        ggml_tensor * y = nullptr;
        if (use_conv_direct) {
            y = ggml_conv_2d_direct(ctx, c.w, x, s0, s1, p0, p1, 1, 1);
        } else {
            // im2col F32 + mul_mat(w_2d, im2col_2d): hits AVX-512 F16xF32 GEMM on CPU
            ggml_tensor * im2 = ggml_im2col(ctx, c.w, x, s0, s1, p0, p1, 1, 1, true, GGML_TYPE_F32);
            const int64_t K   = im2->ne[0];
            const int64_t OW  = im2->ne[1];
            const int64_t OH  = im2->ne[2];
            const int64_t N   = im2->ne[3];
            const int64_t OC  = c.w->ne[3];
            ggml_tensor * w2d = ggml_reshape_2d(ctx, c.w, K, OC);
            ggml_tensor * i2d = ggml_reshape_2d(ctx, im2, K, OW * OH * N);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w2d, i2d); // [OC, OW*OH*N]
            mm = ggml_reshape_4d(ctx, mm, OC, OW, OH, N);
            y  = ggml_cont(ctx, ggml_permute(ctx, mm, 2, 0, 1, 3)); // [OW, OH, OC, N]
        }
        if (c.b) {
            // Pre-expand 4D bias view so CONV_2D -> ADD stay adjacent for Vulkan CONV_2D_ADD fusion.
            ggml_tensor * b4 = ggml_reshape_4d(ctx, c.b, 1, 1, c.w->ne[3], 1);
            pre_nodes.push_back(b4);
            y = ggml_add(ctx, y, b4);
        }
        return y;
    }

    ggml_tensor * group_norm_affine(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  w,
        ggml_tensor *  b,
        int            groups,
        std::vector<ggml_tensor *> & pre_nodes) const
    {
        const int g = std::min<int>(groups, static_cast<int>(x->ne[2]));
        const int64_t C = x->ne[2];
        // Pre-expand weight/bias views and avoid *_inplace intermediates so Vulkan fuses
        // GROUP_NORM -> MUL -> ADD -> SILU into a single dispatch (ggml_can_fuse requires
        // contiguous nodes with view_src == nullptr).
        ggml_tensor * w4 = ggml_reshape_4d(ctx, w, 1, 1, C, 1);
        ggml_tensor * b4 = ggml_reshape_4d(ctx, b, 1, 1, C, 1);
        pre_nodes.push_back(w4);
        pre_nodes.push_back(b4);
        ggml_tensor * y = ggml_group_norm(ctx, x, g, 1e-5f);
        y = ggml_mul(ctx, y, w4);
        y = ggml_add(ctx, y, b4);
        return y;
    }

    ggml_tensor * film_res_block(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  t_emb_silu,
        ggml_tensor *  t_one,
        const FiLMResWeights & blk,
        std::vector<ggml_tensor *> & pre_nodes) const
    {
        ggml_tensor * h = group_norm_affine(ctx, x, blk.norm1_w, blk.norm1_b, 8, pre_nodes);
        h = ggml_silu(ctx, h);
        h = conv2d_bias(ctx, h, blk.conv1, 1, 1, 1, 1, pre_nodes);

        // Algebraically fold norm2 affine + FiLM modulation on tiny [oc] vectors:
        //   (gn * w2 + b2) * (1 + sc) + sh = gn * (w2 * (1 + sc)) + (b2 * (1 + sc) + sh)
        // Pre-expand eff_w/eff_b so GROUP_NORM -> MUL -> ADD -> SILU stay adjacent for fusion.
        ggml_tensor * film  = ggml_add(ctx, ggml_mul_mat(ctx, blk.film_w, t_emb_silu), blk.film_b);
        const int64_t oc    = blk.conv2.w->ne[3];
        ggml_tensor * sh    = ggml_view_1d(ctx, film, oc, 0);
        ggml_tensor * sc    = ggml_view_1d(ctx, film, oc, static_cast<size_t>(oc) * sizeof(float));
        ggml_tensor * sc_p1 = ggml_add(ctx, sc, t_one);
        ggml_tensor * eff_w = ggml_reshape_4d(ctx, ggml_mul(ctx, blk.norm2_w, sc_p1), 1, 1, oc, 1);
        ggml_tensor * eff_b = ggml_reshape_4d(ctx, ggml_add(ctx, ggml_mul(ctx, blk.norm2_b, sc_p1), sh), 1, 1, oc, 1);
        pre_nodes.push_back(eff_w);
        pre_nodes.push_back(eff_b);

        const int g = std::min<int>(8, static_cast<int>(h->ne[2]));
        h = ggml_group_norm(ctx, h, g, 1e-5f);
        h = ggml_mul(ctx, h, eff_w);
        h = ggml_add(ctx, h, eff_b);
        h = ggml_silu(ctx, h);
        h = conv2d_bias(ctx, h, blk.conv2, 1, 1, 1, 1, pre_nodes);

        ggml_tensor * skip = blk.skip.w ? conv2d_bias(ctx, x, blk.skip, 1, 1, 0, 0, pre_nodes) : x;
        return ggml_add(ctx, skip, h);
    }

    ggml_tensor * axial_dit_block(
        ggml_context * ctx,
        ggml_tensor *  tokens, // [D, T, K]
        ggml_tensor *  t_emb_silu,
        ggml_tensor *  t_pos,
        ggml_tensor *  t_one,
        const AxialDiTWeights & blk,
        int64_t        T,
        int64_t        K,
        std::vector<ggml_tensor *> & pre_nodes) const
    {
        const int64_t D  = static_cast<int64_t>(cfg.dim);
        const int64_t H  = static_cast<int64_t>(cfg.num_heads);
        const int64_t hd = D / H;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(hd));

        ggml_tensor * mods = ggml_add(ctx, ggml_mul_mat(ctx, blk.ada_w, t_emb_silu), blk.ada_b); // [9*D]
        auto mod_1d = [&](int idx) -> ggml_tensor * {
            return ggml_view_1d(ctx, mods, D, static_cast<size_t>(idx * D) * sizeof(float));
        };
        ggml_tensor * sh_f   = ggml_reshape_3d(ctx, mod_1d(0), D, 1, 1);
        ggml_tensor * sc_fp1 = ggml_reshape_3d(ctx, ggml_add(ctx, mod_1d(1), t_one), D, 1, 1);
        ggml_tensor * g_f    = ggml_reshape_3d(ctx, mod_1d(2), D, 1, 1);
        ggml_tensor * sh_t   = ggml_reshape_3d(ctx, mod_1d(3), D, 1, 1);
        ggml_tensor * sc_tp1 = ggml_reshape_3d(ctx, ggml_add(ctx, mod_1d(4), t_one), D, 1, 1);
        ggml_tensor * g_t    = ggml_reshape_3d(ctx, mod_1d(5), D, 1, 1);
        ggml_tensor * sh_m   = ggml_reshape_3d(ctx, mod_1d(6), D, 1, 1);
        ggml_tensor * sc_mp1 = ggml_reshape_3d(ctx, ggml_add(ctx, mod_1d(7), t_one), D, 1, 1);
        ggml_tensor * g_m    = ggml_reshape_3d(ctx, mod_1d(8), D, 1, 1);
        for (ggml_tensor * p : {sh_f, sc_fp1, g_f, sh_t, sc_tp1, g_t, sh_m, sc_mp1, g_m}) {
            pre_nodes.push_back(p);
        }

        // 1. Frequency attention (along K for each time frame T)
        // Zero-copy split of Q/K/V weights + 2D [D, K*T] GEMMs eliminate 3x CONT + boost CoopMat1 occupancy.
        {
            ggml_tensor * h = ggml_norm(ctx, tokens, 1e-6f);
            h = ggml_add(ctx, ggml_mul(ctx, h, sc_fp1), sh_f);
            ggml_tensor * hf    = ggml_cont(ctx, ggml_permute(ctx, h, 0, 2, 1, 3)); // [D, K, T]
            ggml_tensor * hf_2d = ggml_reshape_2d(ctx, hf, D, K * T);

            ggml_tensor * qw = ggml_view_2d(ctx, blk.af_qkv_w, D, D, blk.af_qkv_w->nb[1], 0);
            ggml_tensor * kw = ggml_view_2d(ctx, blk.af_qkv_w, D, D, blk.af_qkv_w->nb[1], static_cast<size_t>(D) * blk.af_qkv_w->nb[1]);
            ggml_tensor * vw = ggml_view_2d(ctx, blk.af_qkv_w, D, D, blk.af_qkv_w->nb[1], static_cast<size_t>(2 * D) * blk.af_qkv_w->nb[1]);

            ggml_tensor * q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, qw, hf_2d), hd, H, K, T);
            ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, kw, hf_2d), hd, H, K, T);
            ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, vw, hf_2d), hd, H, K, T);

            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), blk.af_qn_w);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), blk.af_kn_w);

            // Fuse permute + F16 cast into single ggml_cpy (eliminates 2x CONT per attn).
            q = ggml_permute(ctx, q, 0, 2, 1, 3); // [hd, K, H, T]
            ggml_tensor * k_f16 = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, K, H, T));
            ggml_tensor * v_f16 = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, K, H, T));

            ggml_tensor * ao = ggml_flash_attn_ext(ctx, q, k_f16, v_f16, nullptr, scale, 0.0f, 0.0f); // [hd, H, K, T]
            ao = ggml_mul_mat(ctx, blk.af_proj_w, ggml_reshape_2d(ctx, ao, D, K * T)); // [D, K*T]
            ao = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ao, D, K, T), 0, 2, 1, 3)); // [D, T, K]
            tokens = ggml_add(ctx, tokens, ggml_mul(ctx, ao, g_f));
        }

        // 2. Time attention (along T with 1D NeoX RoPE for each freq token K)
        {
            ggml_tensor * h = ggml_norm(ctx, tokens, 1e-6f);
            h = ggml_add(ctx, ggml_mul(ctx, h, sc_tp1), sh_t); // [D, T, K]
            ggml_tensor * h_2d = ggml_reshape_2d(ctx, h, D, T * K);

            ggml_tensor * qw = ggml_view_2d(ctx, blk.at_qkv_w, D, D, blk.at_qkv_w->nb[1], 0);
            ggml_tensor * kw = ggml_view_2d(ctx, blk.at_qkv_w, D, D, blk.at_qkv_w->nb[1], static_cast<size_t>(D) * blk.at_qkv_w->nb[1]);
            ggml_tensor * vw = ggml_view_2d(ctx, blk.at_qkv_w, D, D, blk.at_qkv_w->nb[1], static_cast<size_t>(2 * D) * blk.at_qkv_w->nb[1]);

            ggml_tensor * q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, qw, h_2d), hd, H, T, K);
            ggml_tensor * k = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, kw, h_2d), hd, H, T, K);
            ggml_tensor * v = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, vw, h_2d), hd, H, T, K);

            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), blk.at_qn_w);
            k = ggml_mul(ctx, ggml_rms_norm(ctx, k, 1e-6f), blk.at_kn_w);

            q = ggml_rope_ext_inplace(ctx, q, t_pos, nullptr, static_cast<int>(hd), GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext_inplace(ctx, k, t_pos, nullptr, static_cast<int>(hd), GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            q = ggml_permute(ctx, q, 0, 2, 1, 3); // [hd, T, H, K]
            ggml_tensor * k_f16 = ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, T, H, K));
            ggml_tensor * v_f16 = ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, T, H, K));

            ggml_tensor * ao = ggml_flash_attn_ext(ctx, q, k_f16, v_f16, nullptr, scale, 0.0f, 0.0f); // [hd, H, T, K]
            ao = ggml_mul_mat(ctx, blk.at_proj_w, ggml_reshape_2d(ctx, ao, D, T * K)); // [D, T*K]
            ao = ggml_reshape_3d(ctx, ao, D, T, K);
            tokens = ggml_add(ctx, tokens, ggml_mul(ctx, ao, g_t));
        }

        // 3. SwiGLU FFN: 2D [D, T*K] + real leaf w1/w2 triggers Vulkan fused INT8-CM1 MUL_MAT_GATE_UP_SWIGLU
        {
            ggml_tensor * h = ggml_norm(ctx, tokens, 1e-6f);
            h = ggml_add(ctx, ggml_mul(ctx, h, sc_mp1), sh_m); // [D, T, K]
            ggml_tensor * h_2d = ggml_reshape_2d(ctx, h, D, T * K);
            if (blk.mlp_w1_w && blk.mlp_w2_w) {
                ggml_tensor * gate = ggml_mul_mat(ctx, blk.mlp_w1_w, h_2d);
                ggml_tensor * up   = ggml_mul_mat(ctx, blk.mlp_w2_w, h_2d);
                h = ggml_swiglu_split(ctx, gate, up);
            } else {
                h = ggml_swiglu(ctx, ggml_mul_mat(ctx, blk.mlp_w12_w, h_2d));
            }
            h = ggml_mul_mat(ctx, blk.mlp_w3_w, h);                            // [D, T*K]
            tokens = ggml_add(ctx, tokens, ggml_mul(ctx, ggml_reshape_3d(ctx, h, D, T, K), g_m));
        }

        return tokens;
    }

    bool ensure_graph(int T, std::string * err = nullptr) {
        if (graph.T == T && graph.gf != nullptr) {
            return true;
        }
        graph.reset();

        const size_t max_nodes = 4096;
        const size_t ctx_size  = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        graph.ctx_buf.resize(ctx_size);
        ggml_context * ctx = ggml_init({ctx_size, graph.ctx_buf.data(), true});
        if (!ctx) {
            if (err) *err = "ggml_init failed for Overtone graph";
            return false;
        }
        graph.ctx = ctx;

        const int64_t F = static_cast<int64_t>(cfg.n_freq);
        const int64_t C = static_cast<int64_t>(cfg.in_channels);
        const int64_t D = static_cast<int64_t>(cfg.dim);

        std::vector<ggml_tensor *> pre_nodes;
        pre_nodes.reserve(256);

        ggml_tensor * t_xt     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, F, C, 1);
        ggml_tensor * t_y      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, F, C, 1);
        ggml_tensor * t_sincos = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(cfg.t_emb_dim));
        ggml_tensor * t_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_tensor * t_one    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_input(t_xt);
        ggml_set_input(t_y);
        ggml_set_input(t_sincos);
        ggml_set_input(t_pos);
        ggml_set_input(t_one);

        // Timestep MLP: Linear -> SiLU -> Linear
        ggml_tensor * t_emb = ggml_add(ctx, ggml_mul_mat(ctx, t_mlp0_w, t_sincos), t_mlp0_b);
        t_emb = ggml_silu(ctx, t_emb);
        t_emb = ggml_add(ctx, ggml_mul_mat(ctx, t_mlp2_w, t_emb), t_mlp2_b);
        ggml_tensor * t_emb_silu = ggml_silu(ctx, t_emb);
        pre_nodes.push_back(t_emb_silu);

        // Stem: concat([x_t, y], ch=2) -> [T, 1024, 8, 1]
        ggml_tensor * h = conv2d_bias(ctx, ggml_concat(ctx, t_xt, t_y, 2), stem, 1, 1, 1, 1, pre_nodes);

        ggml_tensor * d1 = nullptr;
        if (cfg.variant == "base") {
            const int64_t c1        = static_cast<int64_t>(cfg.c1);
            const int64_t c2        = static_cast<int64_t>(cfg.c2);
            const int64_t low_split = static_cast<int64_t>(cfg.low_split_256);
            const int64_t hi_bins   = 256 - low_split;
            const int64_t n_low_tok = low_split / 2;
            const int64_t n_hi_tok  = hi_bins / 8;
            const int64_t K         = n_low_tok + n_hi_tok;

            ggml_tensor * s1 = film_res_block(ctx, film_res_block(ctx, h, t_emb_silu, t_one, enc1a, pre_nodes), t_emb_silu, t_one, enc1b, pre_nodes);
            ggml_tensor * s2 = film_res_block(ctx, film_res_block(ctx, conv2d_bias(ctx, s1, down1, 1, 4, 1, 0, pre_nodes), t_emb_silu, t_one, enc2a, pre_nodes), t_emb_silu, t_one, enc2b, pre_nodes);

            ggml_tensor * s2_low = ggml_cont(ctx, ggml_view_4d(ctx, s2, T, low_split, c2, 1, s2->nb[1], s2->nb[2], s2->nb[3], 0));
            ggml_tensor * s2_hi  = ggml_cont(ctx, ggml_view_4d(ctx, s2, T, hi_bins, c2, 1, s2->nb[1], s2->nb[2], s2->nb[3], static_cast<size_t>(low_split) * s2->nb[1]));
            ggml_tensor * b_low  = conv2d_bias(ctx, s2_low, down_low, 1, 2, 1, 0, pre_nodes); // [T, 48, D, 1]
            ggml_tensor * b_hi   = conv2d_bias(ctx, s2_hi,  down_hi,  1, 8, 1, 0, pre_nodes); // [T, 20, D, 1]
            ggml_tensor * b      = ggml_concat(ctx, b_low, b_hi, 1);                           // [T, K, D, 1]

            // [T, K, D, 1] -> [D, T, K]
            ggml_tensor * tokens = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, b, 1, 2, 0, 3)), D, T, K);
            ggml_tensor * fpos   = ggml_reshape_3d(ctx, freq_pos, D, 1, K);
            pre_nodes.push_back(fpos);
            tokens = ggml_add(ctx, tokens, fpos);

            for (const auto & blk : blocks) {
                tokens = axial_dit_block(ctx, tokens, t_emb_silu, t_pos, t_one, blk, T, K, pre_nodes);
            }

            // bot_norm (LayerNorm eps=1e-5) -> [T, K, D, 1]
            tokens = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, tokens, 1e-5f), bot_norm_w), bot_norm_b);
            b = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, tokens, D, T, K, 1), 2, 0, 1, 3));

            ggml_tensor * bl = ggml_cont(ctx, ggml_view_4d(ctx, b, T, n_low_tok, D, 1, b->nb[1], b->nb[2], b->nb[3], 0));
            ggml_tensor * bh = ggml_cont(ctx, ggml_view_4d(ctx, b, T, n_hi_tok,  D, 1, b->nb[1], b->nb[2], b->nb[3], static_cast<size_t>(n_low_tok) * b->nb[1]));
            ggml_tensor * ol = conv2d_bias(ctx, ggml_interpolate(ctx, bl, T, low_split, D, 1, GGML_SCALE_MODE_NEAREST), up_low, 1, 1, 1, 1, pre_nodes);
            ggml_tensor * oh = conv2d_bias(ctx, ggml_interpolate(ctx, bh, T, hi_bins,   D, 1, GGML_SCALE_MODE_NEAREST), up_hi,  1, 1, 1, 1, pre_nodes);
            ggml_tensor * u2 = ggml_concat(ctx, ol, oh, 1); // [T, 256, c2, 1]

            ggml_tensor * d2 = film_res_block(ctx, film_res_block(ctx, ggml_concat(ctx, u2, s2, 2), t_emb_silu, t_one, dec2a, pre_nodes), t_emb_silu, t_one, dec2b, pre_nodes);
            ggml_tensor * u1 = conv2d_bias(ctx, ggml_interpolate(ctx, d2, T, F, c2, 1, GGML_SCALE_MODE_NEAREST), up1, 1, 1, 1, 1, pre_nodes);
            d1 = film_res_block(ctx, film_res_block(ctx, ggml_concat(ctx, u1, s1, 2), t_emb_silu, t_one, dec1a, pre_nodes), t_emb_silu, t_one, dec1b, pre_nodes);
            (void)c1;
        } else {
            // Small variant: UniformConvAxialDiT (32 freq tokens)
            const int64_t c2 = static_cast<int64_t>(cfg.c2);
            const int64_t c3 = static_cast<int64_t>(cfg.c3);
            const int64_t K  = 32;

            ggml_tensor * s1 = film_res_block(ctx, h, t_emb_silu, t_one, s_enc1, pre_nodes);
            ggml_tensor * s2 = film_res_block(ctx, conv2d_bias(ctx, s1, s_down1, 1, 4, 1, 0, pre_nodes), t_emb_silu, t_one, s_enc2, pre_nodes);
            ggml_tensor * s3 = film_res_block(ctx, conv2d_bias(ctx, s2, s_down2, 1, 4, 1, 0, pre_nodes), t_emb_silu, t_one, s_enc3, pre_nodes);
            ggml_tensor * b  = conv2d_bias(ctx, s3, s_down3, 1, 2, 1, 0, pre_nodes); // [T, 32, D, 1]

            ggml_tensor * tokens = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, b, 1, 2, 0, 3)), D, T, K);
            ggml_tensor * fpos   = ggml_reshape_3d(ctx, freq_pos, D, 1, K);
            pre_nodes.push_back(fpos);
            tokens = ggml_add(ctx, tokens, fpos);

            for (const auto & blk : blocks) {
                tokens = axial_dit_block(ctx, tokens, t_emb_silu, t_pos, t_one, blk, T, K, pre_nodes);
            }

            tokens = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, tokens, 1e-5f), bot_norm_w), bot_norm_b);
            b = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, tokens, D, T, K, 1), 2, 0, 1, 3));

            ggml_tensor * u3 = conv2d_bias(ctx, ggml_interpolate(ctx, b,  T, 64,  D,  1, GGML_SCALE_MODE_NEAREST), s_up3, 1, 1, 1, 1, pre_nodes);
            ggml_tensor * d3 = film_res_block(ctx, ggml_concat(ctx, u3, s3, 2), t_emb_silu, t_one, s_dec3, pre_nodes);
            ggml_tensor * u2 = conv2d_bias(ctx, ggml_interpolate(ctx, d3, T, 256, c3, 1, GGML_SCALE_MODE_NEAREST), s_up2, 1, 1, 1, 1, pre_nodes);
            ggml_tensor * d2 = film_res_block(ctx, ggml_concat(ctx, u2, s2, 2), t_emb_silu, t_one, s_dec2, pre_nodes);
            ggml_tensor * u1 = conv2d_bias(ctx, ggml_interpolate(ctx, d2, T, F,   c2, 1, GGML_SCALE_MODE_NEAREST), s_up1, 1, 1, 1, 1, pre_nodes);
            d1 = film_res_block(ctx, ggml_concat(ctx, u1, s1, 2), t_emb_silu, t_one, s_dec1, pre_nodes);
        }

        ggml_tensor * h_out = ggml_silu(ctx, group_norm_affine(ctx, d1, head_norm_w, head_norm_b, 8, pre_nodes));
        ggml_tensor * delta = conv2d_bias(ctx, h_out, head, 1, 1, 1, 1, pre_nodes); // [T, 1024, 4, 1]

        ggml_tensor * out = nullptr;
        if (cfg.use_gate && gate_head.w) {
            ggml_tensor * g  = ggml_sigmoid(ctx, conv2d_bias(ctx, h_out, gate_head, 1, 1, 1, 1, pre_nodes)); // [T, 1024, 2, 1]
            ggml_tensor * g0 = ggml_view_4d(ctx, g, T, F, 1, 1, g->nb[1], g->nb[2], g->nb[3], 0);
            ggml_tensor * g1 = ggml_view_4d(ctx, g, T, F, 1, 1, g->nb[1], g->nb[2], g->nb[3], g->nb[2]);
            ggml_tensor * g4 = ggml_concat(ctx, ggml_concat(ctx, g0, g0, 2), ggml_concat(ctx, g1, g1, 2), 2);
            // Put delta as src[0] so MUL(g4, t_y) -> ADD stays adjacent for Vulkan MUL_ADD fusion.
            out = ggml_add(ctx, delta, ggml_mul(ctx, g4, t_y));
        } else {
            out = ggml_add(ctx, t_y, delta);
        }
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        for (ggml_tensor * pn : pre_nodes) {
            ggml_build_forward_expand(gf, pn);
        }
        ggml_build_forward_expand(gf, out);

        if (!ggml_gallocr_alloc_graph(active_allocr(), gf)) {
            if (err) *err = "ggml_gallocr_alloc_graph failed for Overtone";
            graph.reset();
            return false;
        }

        graph.T        = T;
        graph.gf       = gf;
        graph.t_xt     = t_xt;
        graph.t_y      = t_y;
        graph.t_sincos = t_sincos;
        graph.t_pos    = t_pos;
        graph.t_one    = t_one;
        graph.t_out    = out;
        return true;
    }

    // Run single net(x_t, y, t) forward pass; x_t, y, out are [4 * 1024 * T] float32.
    bool eval_net(const float * x_t, const float * y, float t_val, int T, float * out, std::string * err = nullptr) {
        if (!ensure_graph(T, err)) return false;

        const size_t n_spec = static_cast<size_t>(cfg.in_channels) * cfg.n_freq * static_cast<size_t>(T);
        ggml_backend_tensor_set(graph.t_xt, x_t, 0, n_spec * sizeof(float));
        ggml_backend_tensor_set(graph.t_y,  y,   0, n_spec * sizeof(float));

        // Sinusoidal timestep embedding [cos(args), sin(args)]
        const int half = static_cast<int>(cfg.t_emb_dim) / 2;
        std::vector<float> sincos(static_cast<size_t>(cfg.t_emb_dim));
        const double log10k = std::log(10000.0);
        for (int k = 0; k < half; ++k) {
            const double freq = std::exp(-log10k * static_cast<double>(k) / static_cast<double>(half));
            const double arg  = static_cast<double>(t_val) * 1000.0 * freq;
            sincos[static_cast<size_t>(k)]        = static_cast<float>(std::cos(arg));
            sincos[static_cast<size_t>(k + half)] = static_cast<float>(std::sin(arg));
        }
        ggml_backend_tensor_set(graph.t_sincos, sincos.data(), 0, sincos.size() * sizeof(float));

        std::vector<int32_t> pos(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = i;
        ggml_backend_tensor_set(graph.t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        const float one_val = 1.0f;
        ggml_backend_tensor_set(graph.t_one, &one_val, 0, sizeof(float));

        const ggml_status st = ggml_backend_graph_compute(backend, graph.gf);
        if (st != GGML_STATUS_SUCCESS) {
            if (err) *err = "ggml_backend_graph_compute failed in Overtone";
            return false;
        }
        ggml_backend_tensor_get(graph.t_out, out, 0, n_spec * sizeof(float));
        return true;
    }

    // Encode stereo [N] left/right -> [4 * 1024 * T] cubic-compressed M/S STFT.
    int encode_stft(const float * left, const float * right, size_t N, std::vector<float> & spec_out) const {
        const int n_fft  = static_cast<int>(cfg.n_fft);
        const int hop    = static_cast<int>(cfg.hop_length);
        const int n_freq = static_cast<int>(cfg.n_freq);
        const int pad    = n_fft / 2;
        const int T      = static_cast<int>(N / static_cast<size_t>(hop)) + 1;

        spec_out.assign(static_cast<size_t>(4 * n_freq * T), 0.0f);

        std::vector<float> mid(N), side(N);
        for (size_t i = 0; i < N; ++i) {
            mid[i]  = (left[i] + right[i]) * kSqrt2Inv;
            side[i] = (left[i] - right[i]) * kSqrt2Inv;
        }

        std::vector<float> frame(static_cast<size_t>(n_fft));
        std::vector<float> re(static_cast<size_t>(n_fft / 2 + 1));
        std::vector<float> im(static_cast<size_t>(n_fft / 2 + 1));
        std::vector<float> z_re(static_cast<size_t>(n_fft / 2));
        std::vector<float> z_im(static_cast<size_t>(n_fft / 2));

        auto run_chan = [&](const std::vector<float> & sig, int ch_re, int ch_im) {
            for (int t = 0; t < T; ++t) {
                const int64_t base = static_cast<int64_t>(t) * hop - pad;
                for (int n = 0; n < n_fft; ++n) {
                    const size_t idx = reflect_index(base + n, N);
                    frame[static_cast<size_t>(n)] = sig[idx] * hann_win[static_cast<size_t>(n)];
                }
                fft_plan.rfft(frame.data(), re.data(), im.data(), z_re.data(), z_im.data());
                for (int f = 0; f < n_freq; ++f) {
                    const float rr = re[static_cast<size_t>(f)];
                    const float ii = im[static_cast<size_t>(f)];
                    const float mag = std::sqrt(rr * rr + ii * ii);
                    const float sc  = std::pow(mag + 1e-7f, -2.0f / 3.0f);
                    spec_out[(static_cast<size_t>(ch_re) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)] = rr * sc;
                    spec_out[(static_cast<size_t>(ch_im) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)] = ii * sc;
                }
            }
        };

        run_chan(mid,  0, 1);
        run_chan(side, 2, 3);
        return T;
    }

    // Decode [4 * 1024 * T] cubic-compressed M/S STFT -> stereo [N] left/right.
    void decode_stft(const float * spec, int T, size_t N, std::vector<float> & left_out, std::vector<float> & right_out) const {
        const int n_fft  = static_cast<int>(cfg.n_fft);
        const int hop    = static_cast<int>(cfg.hop_length);
        const int n_freq = static_cast<int>(cfg.n_freq);
        const int pad    = n_fft / 2;
        const size_t full_len = static_cast<size_t>(T - 1) * static_cast<size_t>(hop) + static_cast<size_t>(n_fft);

        std::vector<double> mid_acc(full_len, 0.0), side_acc(full_len, 0.0), w_acc(full_len, 0.0);
        std::vector<float> re(static_cast<size_t>(n_fft / 2 + 1), 0.0f);
        std::vector<float> im(static_cast<size_t>(n_fft / 2 + 1), 0.0f);
        std::vector<float> frame(static_cast<size_t>(n_fft));
        std::vector<float> z_re(static_cast<size_t>(n_fft / 2));
        std::vector<float> z_im(static_cast<size_t>(n_fft / 2));

        auto inv_chan = [&](std::vector<double> & acc, int ch_re, int ch_im, bool accum_win) {
            for (int t = 0; t < T; ++t) {
                for (int f = 0; f < n_freq; ++f) {
                    const float cr = std::clamp(spec[(static_cast<size_t>(ch_re) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)], -12.0f, 12.0f);
                    const float ci = std::clamp(spec[(static_cast<size_t>(ch_im) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)], -12.0f, 12.0f);
                    const float m2 = cr * cr + ci * ci;
                    re[static_cast<size_t>(f)] = cr * m2;
                    im[static_cast<size_t>(f)] = ci * m2;
                }
                re[static_cast<size_t>(n_freq)] = 0.0f;
                im[static_cast<size_t>(n_freq)] = 0.0f;

                fft_plan.irfft(re.data(), im.data(), frame.data(), z_re.data(), z_im.data());
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(hop);
                for (int n = 0; n < n_fft; ++n) {
                    const double w = static_cast<double>(hann_win[static_cast<size_t>(n)]);
                    acc[off + static_cast<size_t>(n)] += static_cast<double>(frame[static_cast<size_t>(n)]) * w;
                    if (accum_win) w_acc[off + static_cast<size_t>(n)] += w * w;
                }
            }
        };

        inv_chan(mid_acc,  0, 1, true);
        inv_chan(side_acc, 2, 3, false);

        left_out.resize(N);
        right_out.resize(N);
        for (size_t i = 0; i < N; ++i) {
            const size_t idx = i + static_cast<size_t>(pad);
            const double den = (idx < full_len && w_acc[idx] > 1e-8) ? w_acc[idx] : 1.0;
            const float m = (idx < full_len) ? static_cast<float>(mid_acc[idx]  / den) : 0.0f;
            const float s = (idx < full_len) ? static_cast<float>(side_acc[idx] / den) : 0.0f;
            left_out[i]  = (m + s) * kSqrt2Inv;
            right_out[i] = (m - s) * kSqrt2Inv;
        }
    }

    // Optional pause-floor guard: in frames whose speech-band (100..4000 Hz) input energy is
    // deep below active speech (noise/silence pauses), blend >8 kHz bins back toward the input
    // spectrum so vintage/noisy tape hiss in pauses is never boosted into 12-24 kHz.
    void apply_pause_gate(std::vector<float> & x_hat, const std::vector<float> & y_in, int T) const {
        const int n_freq = static_cast<int>(cfg.n_freq);
        // Bin frequency = f * 23.4375 Hz -> 100 Hz = bin 4, 4000 Hz = bin 171, 8000 Hz = bin 341
        const int b_lo = 4;
        const int b_hi = std::min(171, n_freq - 1);
        const int b_cut = 341; // 8 kHz

        std::vector<float> frame_e(static_cast<size_t>(T), 0.0f);
        for (int t = 0; t < T; ++t) {
            double e = 0.0;
            for (int f = b_lo; f <= b_hi; ++f) {
                const float mr = y_in[(0 * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)];
                const float mi = y_in[(1 * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T) + static_cast<size_t>(t)];
                const double m2 = static_cast<double>(mr * mr + mi * mi);
                // Invert cubic compression: |Z|^2 = |Z_c|^6
                e += m2 * m2 * m2;
            }
            frame_e[static_cast<size_t>(t)] = static_cast<float>(10.0 * std::log10(e / static_cast<double>(b_hi - b_lo + 1) + 1e-18));
        }

        std::vector<float> sorted_e = frame_e;
        std::sort(sorted_e.begin(), sorted_e.end());
        const float p90 = sorted_e[static_cast<size_t>(0.90f * static_cast<float>(T - 1))];
        const float gate_hi = p90 - 22.0f;
        const float gate_lo = p90 - 34.0f;

        // 3-frame temporal smoothing of gate alpha to avoid pumping
        std::vector<float> alpha(static_cast<size_t>(T), 1.0f);
        for (int t = 0; t < T; ++t) {
            const float a = (frame_e[static_cast<size_t>(t)] - gate_lo) / std::max(gate_hi - gate_lo, 1.0f);
            alpha[static_cast<size_t>(t)] = std::clamp(a, 0.0f, 1.0f);
        }
        std::vector<float> smooth_a = alpha;
        for (int t = 0; t < T; ++t) {
            const float a0 = alpha[static_cast<size_t>(std::max(0, t - 1))];
            const float a1 = alpha[static_cast<size_t>(t)];
            const float a2 = alpha[static_cast<size_t>(std::min(T - 1, t + 1))];
            smooth_a[static_cast<size_t>(t)] = 0.25f * a0 + 0.50f * a1 + 0.25f * a2;
        }

        for (int c = 0; c < 4; ++c) {
            for (int f = b_cut; f < n_freq; ++f) {
                // Smooth frequency taper from 8 kHz (bin 341) to 10 kHz (bin 427)
                const float f_taper = std::clamp(static_cast<float>(f - b_cut) / 86.0f, 0.0f, 1.0f);
                const size_t row = (static_cast<size_t>(c) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T);
                for (int t = 0; t < T; ++t) {
                    const float keep = 1.0f - f_taper * (1.0f - smooth_a[static_cast<size_t>(t)]);
                    x_hat[row + static_cast<size_t>(t)] = keep * x_hat[row + static_cast<size_t>(t)] + (1.0f - keep) * y_in[row + static_cast<size_t>(t)];
                }
            }
        }
    }

    bool enhance_chunk(
        const float * left_in,
        const float * right_in,
        size_t N,
        int steps,
        bool midpoint,
        uint64_t seed,
        bool pause_gate,
        const float * override_eps,
        std::vector<float> & left_out,
        std::vector<float> & right_out,
        double & stft_ms,
        double & neural_ms,
        double & istft_ms)
    {
        using clk = std::chrono::steady_clock;

        // 1. RMS normalize stereo chunk to target_rms = 0.1
        double sum_sq = 0.0;
        for (size_t i = 0; i < N; ++i) {
            sum_sq += static_cast<double>(left_in[i]) * left_in[i] + static_cast<double>(right_in[i]) * right_in[i];
        }
        const float rms  = std::max(static_cast<float>(std::sqrt(sum_sq / std::max<double>(2.0 * static_cast<double>(N), 1.0))), 1e-4f);
        const float gain = 0.1f / rms;
        std::vector<float> l_norm(N), r_norm(N);
        for (size_t i = 0; i < N; ++i) {
            l_norm[i] = left_in[i]  * gain;
            r_norm[i] = right_in[i] * gain;
        }

        // 2. Cubic M/S complex STFT
        const auto t0 = clk::now();
        std::vector<float> y_spec;
        const int T = encode_stft(l_norm.data(), r_norm.data(), N, y_spec);
        const auto t1 = clk::now();
        stft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        const size_t n_spec = y_spec.size();
        const int n_freq = static_cast<int>(cfg.n_freq);
        std::vector<float> x(n_spec);

        // 3. Prior sample: x = y + sigma_env * eps
        if (override_eps) {
            for (int c = 0; c < 4; ++c) {
                for (int f = 0; f < n_freq; ++f) {
                    const float se = sigma_env[static_cast<size_t>(f)];
                    const size_t row = (static_cast<size_t>(c) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T);
                    for (int t = 0; t < T; ++t) {
                        x[row + static_cast<size_t>(t)] = y_spec[row + static_cast<size_t>(t)] + se * override_eps[row + static_cast<size_t>(t)];
                    }
                }
            }
        } else {
            std::mt19937_64 rng(seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int c = 0; c < 4; ++c) {
                for (int f = 0; f < n_freq; ++f) {
                    const float se = sigma_env[static_cast<size_t>(f)];
                    const size_t row = (static_cast<size_t>(c) * static_cast<size_t>(n_freq) + static_cast<size_t>(f)) * static_cast<size_t>(T);
                    for (int t = 0; t < T; ++t) {
                        x[row + static_cast<size_t>(t)] = y_spec[row + static_cast<size_t>(t)] + se * nd(rng);
                    }
                }
            }
        }

        // 4. Flow-matching ODE integration
        const auto tn0 = clk::now();
        std::vector<float> x1(n_spec);
        std::vector<float> x_mid;
        if (midpoint) x_mid.resize(n_spec);

        steps = std::max(1, steps);
        const float dt = 1.0f / static_cast<float>(steps);
        for (int i = 0; i < steps; ++i) {
            const float t_cur = static_cast<float>(i) * dt;
            if (!eval_net(x.data(), y_spec.data(), t_cur, T, x1.data())) {
                return false;
            }
            if (!midpoint) {
                if (i == steps - 1) {
                    x.swap(x1);
                } else {
                    const float inv_1mt = 1.0f / std::max(1.0f - t_cur, 1e-4f);
                    const float step_k  = dt * inv_1mt;
                    for (size_t k = 0; k < n_spec; ++k) {
                        x[k] = x[k] + step_k * (x1[k] - x[k]);
                    }
                }
            } else {
                const float inv_1mt = 1.0f / std::max(1.0f - t_cur, 1e-4f);
                const float half_k  = 0.5f * dt * inv_1mt;
                for (size_t k = 0; k < n_spec; ++k) {
                    x_mid[k] = x[k] + half_k * (x1[k] - x[k]);
                }
                const float t_mid = t_cur + 0.5f * dt;
                if (!eval_net(x_mid.data(), y_spec.data(), t_mid, T, x1.data())) {
                    return false;
                }
                if (i == steps - 1) {
                    x.swap(x1);
                } else {
                    const float inv_mid = 1.0f / std::max(1.0f - t_mid, 1e-4f);
                    const float step_k  = dt * inv_mid;
                    for (size_t k = 0; k < n_spec; ++k) {
                        x[k] = x[k] + step_k * (x1[k] - x_mid[k]);
                    }
                }
            }
        }
        const auto tn1 = clk::now();
        neural_ms += std::chrono::duration<double, std::milli>(tn1 - tn0).count();

        if (pause_gate) {
            apply_pause_gate(x, y_spec, T);
        }

        // 5. Inverse STFT + restore original RMS scale
        const auto ti0 = clk::now();
        decode_stft(x.data(), T, N, left_out, right_out);
        const float inv_gain = 1.0f / gain;
        for (size_t i = 0; i < N; ++i) {
            left_out[i]  *= inv_gain;
            right_out[i] *= inv_gain;
        }
        const auto ti1 = clk::now();
        istft_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        return true;
    }
};

OvertoneModel::OvertoneModel() : impl_(std::make_unique<Impl>()) {}
OvertoneModel::~OvertoneModel() = default;
OvertoneModel::OvertoneModel(OvertoneModel &&) noexcept = default;
OvertoneModel & OvertoneModel::operator=(OvertoneModel &&) noexcept = default;

bool OvertoneModel::load(const std::string & gguf_path, OvertoneLoadOptions opts, std::string * err) {
    unload();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (gctx) gguf_free(gctx);
        if (err) *err = "Failed to open Overtone GGUF: " + gguf_path;
        return false;
    }

    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    if (arch != "overtone") {
        if (err) *err = "Expected general.architecture=overtone, got: " + arch;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }

    auto & c = impl_->cfg;
    c.variant       = get_str_kv(gctx, "overtone.variant", "base");
    c.sample_rate   = get_u32_kv(gctx, "overtone.sample_rate", 48000);
    c.n_fft         = get_u32_kv(gctx, "overtone.n_fft", 2048);
    c.hop_length    = get_u32_kv(gctx, "overtone.hop_length", 512);
    c.n_freq        = get_u32_kv(gctx, "overtone.n_freq", 1024);
    c.in_channels   = get_u32_kv(gctx, "overtone.in_channels", 4);
    c.c1            = get_u32_kv(gctx, "overtone.c1", c.variant == "base" ? 64 : 48);
    c.c2            = get_u32_kv(gctx, "overtone.c2", c.variant == "base" ? 128 : 96);
    c.c3            = get_u32_kv(gctx, "overtone.c3", c.variant == "base" ? 0 : 192);
    c.dim           = get_u32_kv(gctx, "overtone.dim", c.variant == "base" ? 384 : 320);
    c.depth         = get_u32_kv(gctx, "overtone.depth", c.variant == "base" ? 8 : 6);
    c.num_heads     = get_u32_kv(gctx, "overtone.num_heads", c.variant == "base" ? 6 : 5);
    c.ffn_dim       = get_u32_kv(gctx, "overtone.ffn_dim", c.variant == "base" ? 1024 : 896);
    c.t_emb_dim     = get_u32_kv(gctx, "overtone.t_emb_dim", 256);
    c.low_split_256 = get_u32_kv(gctx, "overtone.low_split_256", c.variant == "base" ? 96 : 0);
    c.use_gate      = get_u32_kv(gctx, "overtone.use_gate", c.variant == "base" ? 1 : 0) != 0;

    impl_->cpu_threads = opts.cpu_threads > 0
        ? opts.cpu_threads
        : std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));

    // Init backend
    if (opts.shared_backend) {
        impl_->backend          = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend     = false;
        impl_->backend_name_str = ggml_backend_name(impl_->backend);
        impl_->use_vulkan       = (impl_->backend_name_str.find("Vulkan") != std::string::npos);
    } else {
        if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
            if (ggml_backend_cuda_get_device_count() > 0) {
                impl_->backend = ggml_backend_cuda_init(opts.gpu_device);
            }
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
            if (!impl_->backend && ggml_backend_vk_get_device_count() > 0) {
                impl_->backend    = ggml_backend_vk_init(opts.gpu_device);
                impl_->use_vulkan = (impl_->backend != nullptr);
            }
#endif
#ifdef LLAMA_VOICE_USE_METAL
            if (!impl_->backend) {
                impl_->backend = ggml_backend_metal_init();
            }
#endif
        }
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, impl_->cpu_threads);
            impl_->use_vulkan = false;
        }
        impl_->owns_backend     = true;
        impl_->backend_name_str = ggml_backend_name(impl_->backend);
    }

    // Conv2D mode: Vulkan uses CoopMat1 conv_halo.comp via ggml_conv_2d_direct (zero im2col buffer!).
    // CPU defaults to ggml_conv_2d_direct too (low RAM), with GGML_ARIFI_OVERTONE_CONV_DIRECT=0|1 override.
    impl_->use_conv_direct = true;
    if (const char * ev = std::getenv("GGML_ARIFI_OVERTONE_CONV_DIRECT")) {
        if (ev[0] == '0' && ev[1] == '\0') impl_->use_conv_direct = false;
        if (ev[0] == '1' && ev[1] == '\0') impl_->use_conv_direct = true;
    }

    impl_->w_ctx = meta_ctx;
    impl_->w_buf = ggml_backend_alloc_ctx_tensors(meta_ctx, impl_->backend);
    if (!impl_->w_buf) {
        if (err) *err = "Failed to allocate backend buffer for Overtone weights";
        gguf_free(gctx);
        unload();
        return false;
    }
    impl_->total_w_bytes = ggml_backend_buffer_get_size(impl_->w_buf);

    // Load tensor payload from GGUF file
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "Failed to reopen GGUF for tensor data: " + gguf_path;
        gguf_free(gctx);
        unload();
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gctx);
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t   = ggml_get_tensor(meta_ctx, name);
        if (!t) continue;
        const size_t nb  = ggml_nbytes(t);
        const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
        if (staging.size() < nb) staging.resize(nb);
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nb));
        if (!fin) {
            if (err) *err = std::string("Short read on tensor: ") + name;
            gguf_free(gctx);
            unload();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nb);
    }
    gguf_free(gctx);

    // Bind tensor handles
    auto req = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
        if (!t && err && err->empty()) *err = "Missing Overtone tensor: " + name;
        return t;
    };
    auto opt = [&](const std::string & name) -> ggml_tensor * {
        return ggml_get_tensor(meta_ctx, name.c_str());
    };
    auto bind_conv = [&](const std::string & prefix, Conv2dWeights & out) {
        out.w = req(prefix + ".weight");
        out.b = req(prefix + ".bias");
    };
    auto bind_res = [&](const std::string & prefix, FiLMResWeights & out) {
        out.norm1_w = req(prefix + ".norm1.weight");
        out.norm1_b = req(prefix + ".norm1.bias");
        bind_conv(prefix + ".conv1", out.conv1);
        out.norm2_w = req(prefix + ".norm2.weight");
        out.norm2_b = req(prefix + ".norm2.bias");
        bind_conv(prefix + ".conv2", out.conv2);
        out.film_w  = req(prefix + ".film.1.weight");
        out.film_b  = req(prefix + ".film.1.bias");
        out.skip.w  = opt(prefix + ".skip.weight");
        out.skip.b  = opt(prefix + ".skip.bias");
    };

    std::string bind_err;
    if (!err) err = &bind_err;

    impl_->t_mlp0_w = req("t_embedder.mlp.0.weight");
    impl_->t_mlp0_b = req("t_embedder.mlp.0.bias");
    impl_->t_mlp2_w = req("t_embedder.mlp.2.weight");
    impl_->t_mlp2_b = req("t_embedder.mlp.2.bias");
    bind_conv("stem", impl_->stem);

    if (c.variant == "base") {
        bind_res("enc1a", impl_->enc1a);
        bind_res("enc1b", impl_->enc1b);
        bind_conv("down1", impl_->down1);
        bind_res("enc2a", impl_->enc2a);
        bind_res("enc2b", impl_->enc2b);
        bind_conv("down_low", impl_->down_low);
        bind_conv("down_hi", impl_->down_hi);
        bind_conv("up_low", impl_->up_low);
        bind_conv("up_hi", impl_->up_hi);
        bind_res("dec2a", impl_->dec2a);
        bind_res("dec2b", impl_->dec2b);
        bind_conv("up1", impl_->up1);
        bind_res("dec1a", impl_->dec1a);
        bind_res("dec1b", impl_->dec1b);
    } else {
        bind_res("enc1", impl_->s_enc1);
        bind_conv("down1", impl_->s_down1);
        bind_res("enc2", impl_->s_enc2);
        bind_conv("down2", impl_->s_down2);
        bind_res("enc3", impl_->s_enc3);
        bind_conv("down3", impl_->s_down3);
        bind_conv("up3", impl_->s_up3);
        bind_res("dec3", impl_->s_dec3);
        bind_conv("up2", impl_->s_up2);
        bind_res("dec2", impl_->s_dec2);
        bind_conv("up1", impl_->s_up1);
        bind_res("dec1", impl_->s_dec1);
    }

    impl_->freq_pos   = req("freq_pos");
    impl_->bot_norm_w = req("bot_norm.weight");
    impl_->bot_norm_b = req("bot_norm.bias");

    impl_->blocks.resize(c.depth);
    for (uint32_t i = 0; i < c.depth; ++i) {
        const std::string p = "blocks." + std::to_string(i);
        auto & b = impl_->blocks[i];
        b.ada_w     = req(p + ".adaLN.1.weight");
        b.ada_b     = req(p + ".adaLN.1.bias");
        b.af_qkv_w  = req(p + ".attn_f.qkv.weight");
        b.af_qn_w   = req(p + ".attn_f.q_norm.weight");
        b.af_kn_w   = req(p + ".attn_f.k_norm.weight");
        b.af_proj_w = req(p + ".attn_f.proj.weight");
        b.at_qkv_w  = req(p + ".attn_t.qkv.weight");
        b.at_qn_w   = req(p + ".attn_t.q_norm.weight");
        b.at_kn_w   = req(p + ".attn_t.k_norm.weight");
        b.at_proj_w = req(p + ".attn_t.proj.weight");
        b.mlp_w1_w  = opt(p + ".mlp.w1.weight");
        b.mlp_w2_w  = opt(p + ".mlp.w2.weight");
        if (!b.mlp_w1_w || !b.mlp_w2_w) {
            b.mlp_w12_w = req(p + ".mlp.w12.weight");
        }
        b.mlp_w3_w  = req(p + ".mlp.w3.weight");
    }

    impl_->head_norm_w = req("head_norm.weight");
    impl_->head_norm_b = req("head_norm.bias");
    bind_conv("head", impl_->head);
    if (c.use_gate) {
        bind_conv("gate_head", impl_->gate_head);
    }

    if (!err->empty()) {
        unload();
        return false;
    }

    impl_->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    if (!impl_->allocr) {
        *err = "Failed to create ggml_gallocr for Overtone";
        unload();
        return false;
    }

    // Precompute FFT plan, periodic Hann window, and sigma prior envelope
    impl_->fft_plan.init(static_cast<int>(c.n_fft));
    impl_->hann_win.resize(c.n_fft);
    for (uint32_t n = 0; n < c.n_fft; ++n) {
        impl_->hann_win[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(c.n_fft))));
    }
    impl_->sigma_env.resize(c.n_freq);
    for (uint32_t f = 0; f < c.n_freq; ++f) {
        const double frac = static_cast<double>(f) / static_cast<double>(c.n_freq - 1);
        impl_->sigma_env[f] = static_cast<float>(0.08 + (0.28 - 0.08) * std::pow(1.0 - frac, 1.5));
    }

    return true;
}

void OvertoneModel::unload() { impl_->unload(); }
bool OvertoneModel::is_loaded() const noexcept { return impl_->backend != nullptr && impl_->w_buf != nullptr; }
const OvertoneConfig & OvertoneModel::config() const noexcept { return impl_->cfg; }
const std::string & OvertoneModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * OvertoneModel::raw_backend() const noexcept { return impl_->backend; }
size_t OvertoneModel::weight_bytes() const noexcept { return impl_->total_w_bytes; }

void OvertoneModel::set_shared_allocr(void * shared) noexcept {
    impl_->graph.reset();
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}

OvertoneResult OvertoneModel::enhance_stereo(
    std::span<const float> left,
    std::span<const float> right,
    uint32_t               input_sample_rate,
    OvertoneOptions        opts)
{
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();

    OvertoneResult res;
    res.sample_rate = impl_->cfg.sample_rate;
    res.channels    = 2;
    if (!is_loaded() || left.empty() || left.size() != right.size()) {
        return res;
    }

    std::vector<float> l48 = resample_to_48k(left,  input_sample_rate, impl_->cfg.sample_rate);
    std::vector<float> r48 = resample_to_48k(right, input_sample_rate, impl_->cfg.sample_rate);
    const size_t N = l48.size();
    for (size_t i = 0; i < N; ++i) {
        l48[i] = std::clamp(l48[i], -1.0f, 1.0f);
        r48[i] = std::clamp(r48[i], -1.0f, 1.0f);
    }

    const int hop          = static_cast<int>(impl_->cfg.hop_length);
    const int chunk_frames = std::max(64, static_cast<int>(std::lround(static_cast<double>(opts.chunk_seconds) * impl_->cfg.sample_rate / hop)));
    const size_t chunk_len = static_cast<size_t>(chunk_frames - 1) * static_cast<size_t>(hop);
    const size_t hop_len   = std::max<size_t>(static_cast<size_t>(hop) * 8, static_cast<size_t>(static_cast<double>(chunk_len) * (1.0 - std::clamp(opts.overlap, 0.0f, 0.75f))));

    if (N <= chunk_len) {
        res.chunks = 1;
        impl_->enhance_chunk(l48.data(), r48.data(), N, opts.steps, opts.midpoint, opts.seed, opts.pause_gate, nullptr,
                             res.left_48k, res.right_48k, res.stft_ms, res.neural_ms, res.istft_ms);
    } else {
        std::vector<double> out_l(N, 0.0), out_r(N, 0.0), w_sum(N, 0.0);
        const size_t fade = chunk_len > hop_len ? (chunk_len - hop_len) : 0;
        std::vector<double> win(chunk_len, 1.0);
        if (fade > 0) {
            for (size_t i = 0; i < fade; ++i) {
                const double r = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, fade - 1))));
                win[i] = r;
                win[chunk_len - 1 - i] = r;
            }
        }

        std::vector<float> seg_l, seg_r, yl, yr;
        const size_t min_tail_len = static_cast<size_t>(63) * static_cast<size_t>(hop);
        size_t pos = 0;
        uint64_t chunk_idx = 0;
        while (pos < N) {
            const size_t end     = std::min(N, pos + chunk_len);
            const size_t orig_l  = end - pos;
            // Avoid wasting GPU compute padding a short final tail out to full chunk_len;
            // Axial DiT RoPE + stride-1 time convs work natively at any T >= 64.
            const size_t run_len = (orig_l < chunk_len) ? std::max(orig_l, min_tail_len) : chunk_len;
            seg_l.resize(run_len);
            seg_r.resize(run_len);
            std::memcpy(seg_l.data(), l48.data() + pos, orig_l * sizeof(float));
            std::memcpy(seg_r.data(), r48.data() + pos, orig_l * sizeof(float));
            if (orig_l < run_len) {
                for (size_t i = orig_l; i < run_len; ++i) {
                    const size_t ri = reflect_index(static_cast<int64_t>(i), orig_l);
                    seg_l[i] = l48[pos + ri];
                    seg_r[i] = r48[pos + ri];
                }
            }

            if (!impl_->enhance_chunk(seg_l.data(), seg_r.data(), run_len, opts.steps, opts.midpoint,
                                      opts.seed + chunk_idx, opts.pause_gate, nullptr,
                                      yl, yr, res.stft_ms, res.neural_ms, res.istft_ms)) {
                break;
            }
            ++res.chunks;

            for (size_t i = 0; i < orig_l; ++i) {
                double w = win[i];
                if (pos == 0 && i < fade) w = 1.0;
                if (end == N && i >= orig_l - std::min(fade, orig_l)) w = 1.0;
                out_l[pos + i] += static_cast<double>(yl[i]) * w;
                out_r[pos + i] += static_cast<double>(yr[i]) * w;
                w_sum[pos + i] += w;
            }

            if (end == N) break;
            pos += hop_len;
            ++chunk_idx;
        }

        res.left_48k.resize(N);
        res.right_48k.resize(N);
        for (size_t i = 0; i < N; ++i) {
            const double inv = w_sum[i] > 1e-8 ? (1.0 / w_sum[i]) : 1.0;
            res.left_48k[i]  = static_cast<float>(out_l[i] * inv);
            res.right_48k[i] = static_cast<float>(out_r[i] * inv);
        }
    }

    if (opts.soft_limit) {
        auto soft = [](float v) {
            if (std::abs(v) <= 0.90f) return v;
            const float s = v >= 0.0f ? 1.0f : -1.0f;
            return s * (0.90f + 0.06f * std::tanh((std::abs(v) - 0.90f) / 0.06f));
        };
        for (float & v : res.left_48k)  v = soft(v);
        for (float & v : res.right_48k) v = soft(v);
    } else {
        for (float & v : res.left_48k)  v = std::clamp(v, -1.0f, 1.0f);
        for (float & v : res.right_48k) v = std::clamp(v, -1.0f, 1.0f);
    }

    const auto t_end = clk::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double audio_ms = 1000.0 * static_cast<double>(N) / static_cast<double>(impl_->cfg.sample_rate);
    res.rtf = res.total_ms > 0.0 ? (audio_ms / res.total_ms) : 0.0;
    return res;
}

OvertoneResult OvertoneModel::enhance_mono(
    std::span<const float> audio,
    uint32_t               input_sample_rate,
    OvertoneOptions        opts)
{
    OvertoneResult res = enhance_stereo(audio, audio, input_sample_rate, opts);
    if (!res.left_48k.empty() && res.left_48k.size() == res.right_48k.size()) {
        for (size_t i = 0; i < res.left_48k.size(); ++i) {
            res.left_48k[i] = 0.5f * (res.left_48k[i] + res.right_48k[i]);
        }
        res.right_48k.clear();
        res.channels = 1;
    }
    return res;
}

OvertoneResult OvertoneModel::enhance_stereo_with_eps(
    std::span<const float> left_48k,
    std::span<const float> right_48k,
    std::span<const float> eps_4_1024_t,
    int                    steps,
    bool                   midpoint)
{
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    OvertoneResult res;
    res.sample_rate = impl_->cfg.sample_rate;
    res.channels    = 2;
    if (!is_loaded() || left_48k.empty() || left_48k.size() != right_48k.size()) return res;

    const size_t N = left_48k.size();
    const int T = static_cast<int>(N / static_cast<size_t>(impl_->cfg.hop_length)) + 1;
    const size_t expected_eps = static_cast<size_t>(4) * impl_->cfg.n_freq * static_cast<size_t>(T);
    if (eps_4_1024_t.size() != expected_eps) return res;

    res.chunks = 1;
    impl_->enhance_chunk(left_48k.data(), right_48k.data(), N, steps, midpoint, 0, false, eps_4_1024_t.data(),
                         res.left_48k, res.right_48k, res.stft_ms, res.neural_ms, res.istft_ms);
    const auto t_end = clk::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double audio_ms = 1000.0 * static_cast<double>(N) / static_cast<double>(impl_->cfg.sample_rate);
    res.rtf = res.total_ms > 0.0 ? (audio_ms / res.total_ms) : 0.0;
    return res;
}

} // namespace llama_voice
