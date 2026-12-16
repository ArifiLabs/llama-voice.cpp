#include "llama_voice/ap_bwe.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#ifdef LLAMA_VOICE_USE_VULKAN
#include "ggml-vulkan.h"
#endif
#ifdef LLAMA_VOICE_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef LLAMA_VOICE_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi       = 3.14159265358979323846;
constexpr float  kSqrt2Inv = 0.70710678118654752440f;
constexpr float  kRefRms   = 0.05011872336272722f; // 10^(-26.0 / 20.0) matching AP-BWE REF_LEVEL_DB = -26 dBFS

std::string get_str_kv(gguf_context * ctx, const char * key, const std::string & def) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) return def;
    const char * s = gguf_get_val_str(ctx, idx);
    return s ? std::string(s) : def;
}

uint32_t get_u32_kv(gguf_context * ctx, const char * key, uint32_t def) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return def;
    if (gguf_get_kv_type(ctx, idx) == GGUF_TYPE_UINT32) return gguf_get_val_u32(ctx, idx);
    if (gguf_get_kv_type(ctx, idx) == GGUF_TYPE_INT32)  return static_cast<uint32_t>(gguf_get_val_i32(ctx, idx));
    return def;
}

float get_f32_kv(gguf_context * ctx, const char * key, float def) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_FLOAT32) return def;
    return gguf_get_val_f32(ctx, idx);
}

// Fast radix-2 real FFT plan (N = power of 2, e.g. 1024) via half-size complex FFT.
struct RealFftPlan {
    int                N    = 0;
    int                half = 0;
    std::vector<int>   bitrev;
    std::vector<float> tw_re;
    std::vector<float> tw_im;
    std::vector<float> unpack_re;
    std::vector<float> unpack_im;

    void init(int n_fft) {
        N    = n_fft;
        half = n_fft / 2;
        bitrev.resize(static_cast<size_t>(half));
        int log2m = 0;
        while ((1 << log2m) < half) ++log2m;
        for (int i = 0; i < half; ++i) {
            int rev = 0;
            for (int b = 0; b < log2m; ++b) {
                if (i & (1 << b)) rev |= (1 << (log2m - 1 - b));
            }
            bitrev[static_cast<size_t>(i)] = rev;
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
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(N);
            unpack_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            unpack_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }

    void cfft_half(float * re, float * im, bool inverse) const {
        const int M = half;
        for (int len = 2; len <= M; len <<= 1) {
            const int half_len = len >> 1;
            const int step     = M / len;
            for (int i = 0; i < M; i += len) {
                for (int j = 0; j < half_len; ++j) {
                    const float wr = tw_re[static_cast<size_t>(j * step)];
                    const float wi = inverse ? -tw_im[static_cast<size_t>(j * step)] : tw_im[static_cast<size_t>(j * step)];
                    const int u = i + j;
                    const int v = u + half_len;
                    const float vr = re[v] * wr - im[v] * wi;
                    const float vi = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - vr;
                    im[v] = im[u] - vi;
                    re[u] += vr;
                    im[u] += vi;
                }
            }
        }
    }

    void rfft(const float * in_x, float * out_re, float * out_im, float * z_re, float * z_im) const {
        const int M = half;
        for (int m = 0; m < M; ++m) {
            const int r = bitrev[static_cast<size_t>(m)];
            z_re[r] = in_x[2 * m];
            z_im[r] = in_x[2 * m + 1];
        }
        cfft_half(z_re, z_im, false);
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0f;
        out_re[M] = z_re[0] - z_im[0];
        out_im[M] = 0.0f;
        const int q = M / 2;
        for (int k = 1; k < q; ++k) {
            const int mk = M - k;
            const float zkr = z_re[k],  zki = z_im[k];
            const float zmr = z_re[mk], zmi = z_im[mk];
            const float er  = 0.5f * (zkr + zmr);
            const float ei  = 0.5f * (zki - zmi);
            const float or_ = 0.5f * (zki + zmi);
            const float oi_ = 0.5f * (zmr - zkr);
            const float wr  = unpack_re[static_cast<size_t>(k)];
            const float wi  = unpack_im[static_cast<size_t>(k)];
            const float tr  = or_ * wr - oi_ * wi;
            const float ti  = or_ * wi + oi_ * wr;
            out_re[k]  = er + tr;
            out_im[k]  = ei + ti;
            out_re[mk] = er - tr;
            out_im[mk] = ti - ei;
        }
        out_re[q] =  z_re[q];
        out_im[q] = -z_im[q];
    }

    void irfft(const float * in_re, const float * in_im, float * out_x, float * z_re, float * z_im) const {
        const int M = half;
        z_re[bitrev[0]] = 0.5f * (in_re[0] + in_re[M]);
        z_im[bitrev[0]] = 0.5f * (in_re[0] - in_re[M]);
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

inline size_t reflect_index(int64_t idx, size_t n) {
    if (n <= 1) return 0;
    const int64_t period = 2 * static_cast<int64_t>(n - 1);
    int64_t r = idx % period;
    if (r < 0) r += period;
    if (r >= static_cast<int64_t>(n)) r = period - r;
    return static_cast<size_t>(r);
}

// High-quality 24-tap Hann-windowed sinc resampler (polyphase fast-path for exact integer ratios 2x/3x/4x/6x).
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
                out[i] = wsum > 1e-6f ? (acc / wsum) : 0.0f;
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

inline ggml_tensor * layer_norm_1e6(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * h = ggml_norm(ctx, x, 1e-6f);
    h = ggml_mul(ctx, h, w);
    h = ggml_add(ctx, h, b);
    return h;
}

struct ConvNeXtWeights {
    ggml_tensor * dw_w   = nullptr; // [D, 1, 7] CWHN pre-transposed F32
    ggml_tensor * dw_b   = nullptr; // [D]
    ggml_tensor * norm_w = nullptr; // [D]
    ggml_tensor * norm_b = nullptr; // [D]
    ggml_tensor * pw1_w  = nullptr; // [D, 3D]
    ggml_tensor * pw1_b  = nullptr; // [3D]
    ggml_tensor * pw2_w  = nullptr; // [3D, D] (gamma already fused)
    ggml_tensor * pw2_b  = nullptr; // [D]     (gamma already fused)
};

struct StreamWeights {
    ggml_tensor * pre_w      = nullptr; // [7, 513, 512] F16/F32
    ggml_tensor * pre_b      = nullptr; // [512]
    ggml_tensor * pre_norm_w = nullptr; // [512]
    ggml_tensor * pre_norm_b = nullptr; // [512]
    std::vector<ConvNeXtWeights> blocks;
    ggml_tensor * post_norm_w = nullptr; // [512]
    ggml_tensor * post_norm_b = nullptr; // [512]
};

} // namespace

struct ApBweModel::Impl {
    ApBweConfig           cfg;
    ggml_backend_t        backend        = nullptr;
    bool                  owns_backend   = false;
    bool                  use_vulkan     = false;
    std::string           backend_name_str;
    ggml_context *        wctx           = nullptr;
    ggml_backend_buffer_t wbuf           = nullptr;
    ggml_gallocr_t        allocr         = nullptr;
    ggml_gallocr_t        shared_allocr  = nullptr;
    size_t                total_w_bytes  = 0;
    int                   cpu_threads    = 4;

    RealFftPlan           fft_plan;
    std::vector<float>    stft_win; // [n_fft] centered periodic Hann of length win_length

    StreamWeights         mag;
    StreamWeights         pha;
    ggml_tensor *         mag_head_w   = nullptr; // [512, 513]
    ggml_tensor *         mag_head_b   = nullptr; // [513]
    ggml_tensor *         pha_head_r_w = nullptr; // [512, 513]
    ggml_tensor *         pha_head_r_b = nullptr; // [513]
    ggml_tensor *         pha_head_i_w = nullptr; // [512, 513]
    ggml_tensor *         pha_head_i_b = nullptr; // [513]

    // Cached static graph keyed by (T, B) to avoid repeated ggml_gallocr_alloc_graph on matching chunks
    struct CachedGraph {
        int                  T = 0;
        int                  B = 0;
        std::vector<uint8_t> mem;
        ggml_context *       ctx      = nullptr;
        ggml_cgraph *        gf       = nullptr;
        ggml_tensor *        t_mag_in = nullptr;
        ggml_tensor *        t_pha_in = nullptr;
        ggml_tensor *        t_mag_wb = nullptr;
        ggml_tensor *        t_pha_r  = nullptr;
        ggml_tensor *        t_pha_i  = nullptr;

        void reset() {
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            gf = nullptr;
            t_mag_in = t_pha_in = t_mag_wb = t_pha_r = t_pha_i = nullptr;
            mem.clear();
            T = 0;
            B = 0;
        }
    } graph;

    ~Impl() { unload(); }

    void unload() {
        graph.reset();
        if (allocr) { ggml_gallocr_free(allocr); allocr = nullptr; }
        if (wbuf)   { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx)   { ggml_free(wctx); wctx = nullptr; }
        if (backend && owns_backend) {
            ggml_backend_free(backend);
        }
        backend          = nullptr;
        owns_backend     = false;
        use_vulkan       = false;
        backend_name_str.clear();
        total_w_bytes    = 0;
        mag = {};
        pha = {};
        mag_head_w = mag_head_b = pha_head_r_w = pha_head_r_b = pha_head_i_w = pha_head_i_b = nullptr;
    }

    ggml_gallocr_t active_allocr() {
        if (shared_allocr) return shared_allocr;
        if (!allocr && backend) {
            allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        return allocr;
    }

    bool ensure_graph(int T, int B, std::string * err = nullptr) {
        if (graph.gf && graph.T == T && graph.B == B) return true;
        graph.reset();

        const int D      = static_cast<int>(cfg.dim);
        const int n_bins = static_cast<int>(cfg.n_bins);
        const int TB     = T * B;
        const size_t max_nodes = 128u + static_cast<size_t>(cfg.num_layers) * 48u;
        const size_t ctx_mem   = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 256u * 1024u;
        graph.mem.resize(ctx_mem);
        ggml_context * ctx = ggml_init({ ctx_mem, graph.mem.data(), /*no_alloc=*/true });
        if (!ctx) {
            if (err) *err = "ApBweModel: ggml_init failed";
            return false;
        }
        graph.ctx = ctx;

        // Inputs: [T, n_bins=513, B] for ggml_conv_1d
        ggml_tensor * t_mag_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, n_bins, B);
        ggml_tensor * t_pha_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, n_bins, B);
        ggml_set_input(t_mag_in);
        ggml_set_input(t_pha_in);

        auto run_pre = [&](ggml_tensor * in_nb, const StreamWeights & sw) -> ggml_tensor * {
            // Conv1d(513 -> 512, k=7, s=1, pad=3) -> [T, 512, B] -> [512, T*B]
            ggml_tensor * h = ggml_conv_1d(ctx, sw.pre_w, in_nb, 1, 3, 1);
            h = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3)); // [512, T, B]
            h = ggml_reshape_2d(ctx, h, D, TB);
            h = ggml_add(ctx, h, sw.pre_b);
            h = layer_norm_1e6(ctx, h, sw.pre_norm_w, sw.pre_norm_b);
            return h;
        };

        auto run_block = [&](ggml_tensor * x, const ConvNeXtWeights & blk) -> ggml_tensor * {
            ggml_tensor * res = x;
            // Zero-copy batched CWHN depthwise Conv1d(k=7, pad=3, groups=512)
            ggml_tensor * x_cwhn = ggml_permute(ctx, ggml_reshape_4d(ctx, x, D, T, 1, B), 2, 0, 1, 3);
            ggml_tensor * dw_k   = ggml_permute(ctx, ggml_reshape_4d(ctx, blk.dw_w, D, 1, 7, 1), 3, 2, 0, 1);
            ggml_tensor * h      = ggml_conv_2d_dw_direct(ctx, dw_k, x_cwhn, 1, 1, 3, 0, 1, 1);
            h = ggml_reshape_2d(ctx, ggml_permute(ctx, h, 1, 2, 0, 3), D, TB);
            h = ggml_add(ctx, h, blk.dw_b);
            h = layer_norm_1e6(ctx, h, blk.norm_w, blk.norm_b);
            h = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, blk.pw1_w, h), blk.pw1_b));
            // gamma is already fused losslessly into pw2_w and pw2_b at conversion time
            h = ggml_add(ctx, ggml_mul_mat(ctx, blk.pw2_w, h), blk.pw2_b);
            return ggml_add(ctx, res, h);
        };

        ggml_tensor * x_mag = run_pre(t_mag_in, mag);
        ggml_tensor * x_pha = run_pre(t_pha_in, pha);

        // Exact APNet_BWE_Model mutual interaction:
        //   x_mag = x_mag + x_pha
        //   x_pha = x_pha + x_mag  (uses updated x_mag!)
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            x_mag = ggml_add(ctx, x_mag, x_pha);
            x_pha = ggml_add(ctx, x_pha, x_mag);
            x_mag = run_block(x_mag, mag.blocks[l]);
            x_pha = run_block(x_pha, pha.blocks[l]);
        }

        x_mag = layer_norm_1e6(ctx, x_mag, mag.post_norm_w, mag.post_norm_b);
        ggml_tensor * mag_delta = ggml_add(ctx, ggml_mul_mat(ctx, mag_head_w, x_mag), mag_head_b); // [513, T*B]

        x_pha = layer_norm_1e6(ctx, x_pha, pha.post_norm_w, pha.post_norm_b);
        ggml_tensor * pha_r = ggml_add(ctx, ggml_mul_mat(ctx, pha_head_r_w, x_pha), pha_head_r_b); // [513, T*B]
        ggml_tensor * pha_i = ggml_add(ctx, ggml_mul_mat(ctx, pha_head_i_w, x_pha), pha_head_i_b); // [513, T*B]

        ggml_set_output(mag_delta);
        ggml_set_output(pha_r);
        ggml_set_output(pha_i);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        ggml_build_forward_expand(gf, mag_delta);
        ggml_build_forward_expand(gf, pha_r);
        ggml_build_forward_expand(gf, pha_i);

        if (!ggml_gallocr_alloc_graph(active_allocr(), gf)) {
            if (err) *err = "ApBweModel: ggml_gallocr_alloc_graph failed";
            graph.reset();
            return false;
        }

        graph.T        = T;
        graph.B        = B;
        graph.gf       = gf;
        graph.t_mag_in = t_mag_in;
        graph.t_pha_in = t_pha_in;
        graph.t_mag_wb = mag_delta;
        graph.t_pha_r  = pha_r;
        graph.t_pha_i  = pha_i;
        return true;
    }

    // Run one exact-length chunk (mono B=1 or batched stereo B=2).
    bool run_chunk(
        const float * const * ch_in,
        int                   B,
        size_t                N,
        float                 cutoff_hz,
        const ApBweOptions &  opts,
        std::vector<float>    ch_out[2],
        double &              stft_ms,
        double &              neural_ms,
        double &              istft_ms)
    {
        using clk = std::chrono::steady_clock;

        const int n_fft  = static_cast<int>(cfg.n_fft);
        const int hop    = static_cast<int>(cfg.hop_length);
        const int n_bins = static_cast<int>(cfg.n_bins);
        const int pad    = n_fft / 2;
        const int T      = static_cast<int>(N / static_cast<size_t>(hop)) + 1;

        // 1. RMS normalize to REF_LEVEL_DB = -26 dBFS (exact AP-BWE convention)
        // Compute shared RMS across channels so stereo L/R balance is preserved bit-for-bit.
        double sum_sq = 0.0;
        for (int b = 0; b < B; ++b) {
            for (size_t i = 0; i < N; ++i) {
                sum_sq += static_cast<double>(ch_in[b][i]) * static_cast<double>(ch_in[b][i]);
            }
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / std::max<double>(static_cast<double>(B) * static_cast<double>(N), 1.0)));
        if (rms < 1e-6f) {
            for (int b = 0; b < B; ++b) ch_out[b].assign(N, 0.0f);
            return true;
        }
        const float gain     = kRefRms / rms;
        const float inv_gain = 1.0f / gain;

        // 2. Centered reflect-padded STFT (multithreaded) -> [B][n_bins][T] for GGML + original Z_nb for band merge
        const auto t0 = clk::now();
        const size_t n_spec_one = static_cast<size_t>(n_bins) * static_cast<size_t>(T);
        std::vector<float> mag_nb_host(static_cast<size_t>(B) * n_spec_one);
        std::vector<float> pha_nb_host(static_cast<size_t>(B) * n_spec_one);
        std::vector<float> orig_re(static_cast<size_t>(B) * n_spec_one); // layout: [b][t * n_bins + f]
        std::vector<float> orig_im(static_cast<size_t>(B) * n_spec_one);

        std::vector<std::vector<float>> xp(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            xp[static_cast<size_t>(b)].resize(N + static_cast<size_t>(2 * pad));
            for (size_t i = 0; i < N + static_cast<size_t>(2 * pad); ++i) {
                const size_t ri = reflect_index(static_cast<int64_t>(i) - pad, N);
                xp[static_cast<size_t>(b)][i] = ch_in[b][ri] * gain;
            }
        }

        auto stft_worker = [&](int b, int f_beg, int f_end) {
            std::vector<float> frame(static_cast<size_t>(n_fft));
            std::vector<float> re(static_cast<size_t>(n_bins)), im(static_cast<size_t>(n_bins));
            std::vector<float> z_re(static_cast<size_t>(n_fft / 2)), z_im(static_cast<size_t>(n_fft / 2));
            const float * src = xp[static_cast<size_t>(b)].data();
            const float * sw  = stft_win.data();
            const size_t b_off = static_cast<size_t>(b) * n_spec_one;
            for (int t = f_beg; t < f_end; ++t) {
                const float * seg = src + static_cast<size_t>(t * hop);
                for (int k = 0; k < n_fft; ++k) frame[static_cast<size_t>(k)] = seg[k] * sw[k];
                fft_plan.rfft(frame.data(), re.data(), im.data(), z_re.data(), z_im.data());
                const size_t z_off = b_off + static_cast<size_t>(t) * static_cast<size_t>(n_bins);
                std::memcpy(orig_re.data() + z_off, re.data(), static_cast<size_t>(n_bins) * sizeof(float));
                std::memcpy(orig_im.data() + z_off, im.data(), static_cast<size_t>(n_bins) * sizeof(float));
                for (int f = 0; f < n_bins; ++f) {
                    const float rr = re[static_cast<size_t>(f)];
                    const float ii = im[static_cast<size_t>(f)];
                    const float mag = std::sqrt(rr * rr + ii * ii);
                    const size_t idx = b_off + static_cast<size_t>(f) * static_cast<size_t>(T) + static_cast<size_t>(t);
                    mag_nb_host[idx] = std::log(mag + 1e-4f);
                    pha_nb_host[idx] = std::atan2(ii, rr);
                }
            }
        };

        const int n_thr = (T >= 64) ? std::clamp(cpu_threads, 1, 4) : 1;
        for (int b = 0; b < B; ++b) {
            if (n_thr > 1) {
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_thr - 1));
                for (int k = 1; k < n_thr; ++k) {
                    workers.emplace_back(stft_worker, b, (k * T) / n_thr, ((k + 1) * T) / n_thr);
                }
                stft_worker(b, 0, T / n_thr);
                for (auto & th : workers) th.join();
            } else {
                stft_worker(b, 0, T);
            }
        }
        const auto t1 = clk::now();
        stft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 3. GGML dual-stream ConvNeXt forward pass
        const auto tn0 = clk::now();
        if (!ensure_graph(T, B)) return false;
        ggml_backend_tensor_set(graph.t_mag_in, mag_nb_host.data(), 0, mag_nb_host.size() * sizeof(float));
        ggml_backend_tensor_set(graph.t_pha_in, pha_nb_host.data(), 0, pha_nb_host.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        // Output tensors are [513, T * B] (each column is [513] bins for frame t of batch b)
        std::vector<float> mag_delta_out(static_cast<size_t>(B) * n_spec_one);
        std::vector<float> pha_r_out(static_cast<size_t>(B) * n_spec_one);
        std::vector<float> pha_i_out(static_cast<size_t>(B) * n_spec_one);
        ggml_backend_tensor_get(graph.t_mag_wb, mag_delta_out.data(), 0, mag_delta_out.size() * sizeof(float));
        ggml_backend_tensor_get(graph.t_pha_r,  pha_r_out.data(),     0, pha_r_out.size() * sizeof(float));
        ggml_backend_tensor_get(graph.t_pha_i,  pha_i_out.data(),     0, pha_i_out.size() * sizeof(float));
        const auto tn1 = clk::now();
        neural_ms += std::chrono::duration<double, std::milli>(tn1 - tn0).count();

        // 4. Band-merge (clean low-band lock + pause gate + mix + optional air tilt) + iSTFT
        const auto ti0 = clk::now();
        const float bin_hz = static_cast<float>(cfg.sample_rate) / static_cast<float>(n_fft);
        const float xfade  = std::max(50.0f, opts.xfade_hz);
        const float mix    = std::clamp(opts.mix, 0.0f, 1.0f);

        std::vector<float> alpha_f(static_cast<size_t>(n_bins), 0.0f);
        std::vector<float> tilt_f(static_cast<size_t>(n_bins), 1.0f);
        for (int f = 0; f < n_bins; ++f) {
            const float freq = static_cast<float>(f) * bin_hz;
            if (cutoff_hz <= 0.0f) {
                alpha_f[static_cast<size_t>(f)] = mix;
            } else {
                const float u = std::clamp((freq - (cutoff_hz - xfade)) / xfade, 0.0f, 1.0f);
                alpha_f[static_cast<size_t>(f)] = mix * static_cast<float>(0.5 * (1.0 - std::cos(kPi * static_cast<double>(u))));
            }
            if (std::abs(opts.air_tilt_db) > 1e-3f && freq > 10000.0f) {
                const float frac = std::clamp((freq - 10000.0f) / 10000.0f, 0.0f, 1.0f);
                tilt_f[static_cast<size_t>(f)] = std::pow(10.0f, (opts.air_tilt_db * frac) / 20.0f);
            }
        }

        // Optional pause-floor gate computed from low-band (100..max(3600, cutoff) Hz) speech energy.
        // Uses wide dynamic range (p90 - 34..-48 dB) + ±30 ms morphological max dilation before smoothing
        // so leading/trailing unvoiced consonants (s/t/f/p) stay 100% open while dead pauses stay silent.
        std::vector<float> gate_t(static_cast<size_t>(T), 1.0f);
        if (opts.pause_gate && T >= 8) {
            const float hi_hz = std::clamp(std::max(3600.0f, cutoff_hz), 3600.0f, 12000.0f);
            const int b_lo = std::max(1, static_cast<int>(std::lround(100.0f / bin_hz)));
            const int b_hi = std::min(n_bins - 1, static_cast<int>(std::lround(hi_hz / bin_hz)));
            std::vector<float> fe(static_cast<size_t>(T), -120.0f);
            for (int t = 0; t < T; ++t) {
                double e = 0.0;
                for (int b = 0; b < B; ++b) {
                    const size_t z_off = static_cast<size_t>(b) * n_spec_one + static_cast<size_t>(t) * static_cast<size_t>(n_bins);
                    for (int f = b_lo; f <= b_hi; ++f) {
                        const float rr = orig_re[z_off + static_cast<size_t>(f)];
                        const float ii = orig_im[z_off + static_cast<size_t>(f)];
                        e += static_cast<double>(rr * rr + ii * ii);
                    }
                }
                fe[static_cast<size_t>(t)] = static_cast<float>(10.0 * std::log10(e / static_cast<double>(B * (b_hi - b_lo + 1)) + 1e-18));
            }
            std::vector<float> se = fe;
            std::sort(se.begin(), se.end());
            const float p90     = se[static_cast<size_t>(0.90f * static_cast<float>(T - 1))];
            const float gate_hi = p90 - 34.0f;
            const float gate_lo = p90 - 48.0f;
            std::vector<float> raw_g(static_cast<size_t>(T), 1.0f);
            for (int t = 0; t < T; ++t) {
                raw_g[static_cast<size_t>(t)] = std::clamp((fe[static_cast<size_t>(t)] - gate_lo) / std::max(gate_hi - gate_lo, 1.0f), 0.0f, 1.0f);
            }
            // ±18 frame (±30 ms @ 1.67 ms hop) max dilation protects adjacent fricatives/plosives
            std::vector<float> dil_g(static_cast<size_t>(T), 0.0f);
            constexpr int kDilRad = 18;
            for (int t = 0; t < T; ++t) {
                float mx = 0.0f;
                const int t0 = std::max(0, t - kDilRad);
                const int t1 = std::min(T - 1, t + kDilRad);
                for (int tt = t0; tt <= t1; ++tt) {
                    if (raw_g[static_cast<size_t>(tt)] > mx) mx = raw_g[static_cast<size_t>(tt)];
                }
                dil_g[static_cast<size_t>(t)] = mx;
            }
            // Gentle ±4 frame (~6.7 ms) smooth ramp at pause boundaries
            constexpr int kSmRad = 4;
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                int cnt = 0;
                for (int dt = -kSmRad; dt <= kSmRad; ++dt) {
                    const int tt = std::clamp(t + dt, 0, T - 1);
                    acc += dil_g[static_cast<size_t>(tt)];
                    ++cnt;
                }
                gate_t[static_cast<size_t>(t)] = acc / static_cast<float>(cnt);
            }
        }

        const size_t full_len = static_cast<size_t>(T - 1) * static_cast<size_t>(hop) + static_cast<size_t>(n_fft);
        std::vector<double> wsum(full_len, 0.0);
        for (int t = 0; t < T; ++t) {
            const size_t off = static_cast<size_t>(t) * static_cast<size_t>(hop);
            for (int k = 0; k < n_fft; ++k) {
                const double w = static_cast<double>(stft_win[static_cast<size_t>(k)]);
                wsum[off + static_cast<size_t>(k)] += w * w;
            }
        }

        for (int b = 0; b < B; ++b) {
            std::vector<double> acc(full_len, 0.0);
            const size_t b_off = static_cast<size_t>(b) * n_spec_one;
            const float * sw = stft_win.data();

            auto istft_range = [&](int f_beg, int f_end, std::vector<double> & part_out, int & out_off) {
                if (f_beg >= f_end) { out_off = 0; part_out.clear(); return; }
                out_off = f_beg * hop;
                const size_t span = static_cast<size_t>((f_end - 1 - f_beg) * hop + n_fft);
                part_out.assign(span, 0.0);
                std::vector<float> s_re(static_cast<size_t>(n_bins)), s_im(static_cast<size_t>(n_bins));
                std::vector<float> z_re(static_cast<size_t>(n_fft / 2)), z_im(static_cast<size_t>(n_fft / 2));
                std::vector<float> frame(static_cast<size_t>(n_fft));
                for (int t = f_beg; t < f_end; ++t) {
                    const size_t z_off = b_off + static_cast<size_t>(t) * static_cast<size_t>(n_bins);
                    const float gt = gate_t[static_cast<size_t>(t)];
                    for (int f = 0; f < n_bins; ++f) {
                        const float a = alpha_f[static_cast<size_t>(f)] * gt;
                        const float r0 = orig_re[z_off + static_cast<size_t>(f)];
                        const float i0 = orig_im[z_off + static_cast<size_t>(f)];
                        if (a <= 1e-6f) {
                            s_re[static_cast<size_t>(f)] = r0;
                            s_im[static_cast<size_t>(f)] = i0;
                        } else {
                            const size_t nb_idx = b_off + static_cast<size_t>(f) * static_cast<size_t>(T) + static_cast<size_t>(t);
                            const float log_m_wb = std::clamp(mag_nb_host[nb_idx] + mag_delta_out[z_off + static_cast<size_t>(f)], -15.0f, 12.0f);
                            const float m_wb     = std::exp(log_m_wb) * tilt_f[static_cast<size_t>(f)];
                            const float pr       = pha_r_out[z_off + static_cast<size_t>(f)];
                            const float pi_      = pha_i_out[z_off + static_cast<size_t>(f)];
                            const float pn       = std::sqrt(pr * pr + pi_ * pi_) + 1e-12f;
                            const float r_wb     = m_wb * (pr / pn);
                            const float i_wb     = m_wb * (pi_ / pn);
                            s_re[static_cast<size_t>(f)] = (1.0f - a) * r0 + a * r_wb;
                            s_im[static_cast<size_t>(f)] = (1.0f - a) * i0 + a * i_wb;
                        }
                    }
                    s_im[0] = 0.0f;
                    s_im[static_cast<size_t>(n_bins - 1)] = 0.0f;
                    fft_plan.irfft(s_re.data(), s_im.data(), frame.data(), z_re.data(), z_im.data());
                    const size_t loc = static_cast<size_t>((t - f_beg) * hop);
                    for (int k = 0; k < n_fft; ++k) {
                        part_out[loc + static_cast<size_t>(k)] += static_cast<double>(frame[static_cast<size_t>(k)]) * static_cast<double>(sw[k]);
                    }
                }
            };

            if (n_thr > 1) {
                std::vector<std::vector<double>> parts(static_cast<size_t>(n_thr));
                std::vector<int> offs(static_cast<size_t>(n_thr), 0);
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_thr - 1));
                for (int k = 1; k < n_thr; ++k) {
                    workers.emplace_back(istft_range, (k * T) / n_thr, ((k + 1) * T) / n_thr,
                                         std::ref(parts[static_cast<size_t>(k)]), std::ref(offs[static_cast<size_t>(k)]));
                }
                istft_range(0, T / n_thr, parts[0], offs[0]);
                for (auto & th : workers) th.join();
                for (int k = 0; k < n_thr; ++k) {
                    const size_t bo = static_cast<size_t>(offs[static_cast<size_t>(k)]);
                    const auto & pv = parts[static_cast<size_t>(k)];
                    for (size_t i = 0; i < pv.size(); ++i) acc[bo + i] += pv[i];
                }
            } else {
                int off0 = 0;
                istft_range(0, T, acc, off0);
            }

            ch_out[b].resize(N);
            for (size_t i = 0; i < N; ++i) {
                const size_t idx = i + static_cast<size_t>(pad);
                const double den = (idx < full_len && wsum[idx] > 1e-8) ? wsum[idx] : 1.0;
                ch_out[b][i] = static_cast<float>(acc[idx] / den) * inv_gain;
            }
        }

        const auto ti1 = clk::now();
        istft_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        return true;
    }
};

ApBweModel::ApBweModel() : impl_(std::make_unique<Impl>()) {}
ApBweModel::~ApBweModel() = default;
ApBweModel::ApBweModel(ApBweModel &&) noexcept = default;
ApBweModel & ApBweModel::operator=(ApBweModel &&) noexcept = default;

bool ApBweModel::is_ap_bwe_gguf(const std::string & gguf_path) {
    gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx) return false;
    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    gguf_free(gctx);
    return arch == "ap_bwe";
}

bool ApBweModel::load(const std::string & gguf_path, ApBweLoadOptions opts, std::string * err) {
    unload();

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, &meta_ctx };
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (gctx) gguf_free(gctx);
        if (err) *err = "ApBweModel: failed to open GGUF: " + gguf_path;
        return false;
    }

    const std::string arch = get_str_kv(gctx, "general.architecture", "");
    if (arch != "ap_bwe") {
        if (err) *err = "ApBweModel: expected general.architecture=ap_bwe, got: " + arch;
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }

    auto & c = impl_->cfg;
    c.sample_rate       = get_u32_kv(gctx, "ap_bwe.sample_rate", 48000);
    c.lr_sample_rate    = get_u32_kv(gctx, "ap_bwe.lr_sample_rate", 8000);
    c.n_fft             = get_u32_kv(gctx, "ap_bwe.n_fft", 1024);
    c.hop_length        = get_u32_kv(gctx, "ap_bwe.hop_length", 80);
    c.win_length        = get_u32_kv(gctx, "ap_bwe.win_length", 320);
    c.n_bins            = get_u32_kv(gctx, "ap_bwe.n_bins", c.n_fft / 2 + 1);
    c.dim               = get_u32_kv(gctx, "ap_bwe.dim", 512);
    c.intermediate_dim  = get_u32_kv(gctx, "ap_bwe.intermediate_dim", c.dim * 3);
    c.num_layers        = get_u32_kv(gctx, "ap_bwe.num_layers", 8);
    c.default_cutoff_hz = get_f32_kv(gctx, "ap_bwe.default_cutoff_hz", static_cast<float>(c.lr_sample_rate) * 0.5f * 0.97f);

    impl_->cpu_threads = opts.cpu_threads > 0
        ? opts.cpu_threads
        : std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));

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
        }
        impl_->owns_backend     = true;
        impl_->backend_name_str = ggml_backend_name(impl_->backend);
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    const size_t wctx_mem = ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 16);
    impl_->wctx = ggml_init({ wctx_mem, nullptr, /*no_alloc=*/true });
    if (!impl_->wctx) {
        if (err) *err = "ApBweModel: ggml_init for weights failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        unload();
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "ApBweModel: weight buffer allocation failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        unload();
        return false;
    }
    impl_->total_w_bytes = ggml_backend_buffer_get_size(impl_->wbuf);

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "ApBweModel: failed reopening GGUF for tensor data";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        unload();
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
        if (!dst) continue;
        const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
        const size_t sz  = gguf_get_tensor_size(gctx, i);
        staging.resize(sz);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
        ggml_backend_tensor_set(dst, staging.data(), 0, sz);
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    auto req = [&](const std::string & nm) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
        if (!t && err) *err = "ApBweModel: missing tensor " + nm;
        return t;
    };

    auto bind_stream = [&](const std::string & p, StreamWeights & sw) -> bool {
        sw.pre_w       = req(p + ".pre.w");
        sw.pre_b       = req(p + ".pre.b");
        sw.pre_norm_w  = req(p + ".pre_norm.w");
        sw.pre_norm_b  = req(p + ".pre_norm.b");
        sw.post_norm_w = req(p + ".post_norm.w");
        sw.post_norm_b = req(p + ".post_norm.b");
        if (!sw.pre_w || !sw.pre_b || !sw.pre_norm_w || !sw.pre_norm_b || !sw.post_norm_w || !sw.post_norm_b) return false;
        sw.blocks.resize(c.num_layers);
        for (uint32_t l = 0; l < c.num_layers; ++l) {
            const std::string bp = p + ".blk." + std::to_string(l) + ".";
            auto & b = sw.blocks[l];
            b.dw_w   = req(bp + "dw.w");
            b.dw_b   = req(bp + "dw.b");
            b.norm_w = req(bp + "norm.w");
            b.norm_b = req(bp + "norm.b");
            b.pw1_w  = req(bp + "pw1.w");
            b.pw1_b  = req(bp + "pw1.b");
            b.pw2_w  = req(bp + "pw2.w");
            b.pw2_b  = req(bp + "pw2.b");
            if (!b.dw_w || !b.dw_b || !b.norm_w || !b.norm_b || !b.pw1_w || !b.pw1_b || !b.pw2_w || !b.pw2_b) return false;
        }
        return true;
    };

    if (!bind_stream("mag", impl_->mag) || !bind_stream("pha", impl_->pha)) {
        unload();
        return false;
    }

    impl_->mag_head_w   = req("mag.head.w");
    impl_->mag_head_b   = req("mag.head.b");
    impl_->pha_head_r_w = req("pha.head_r.w");
    impl_->pha_head_r_b = req("pha.head_r.b");
    impl_->pha_head_i_w = req("pha.head_i.w");
    impl_->pha_head_i_b = req("pha.head_i.b");
    if (!impl_->mag_head_w || !impl_->mag_head_b ||
        !impl_->pha_head_r_w || !impl_->pha_head_r_b ||
        !impl_->pha_head_i_w || !impl_->pha_head_i_b) {
        unload();
        return false;
    }

    // Precompute FFT plan and centered periodic Hann window of win_length inside n_fft
    impl_->fft_plan.init(static_cast<int>(c.n_fft));
    impl_->stft_win.assign(c.n_fft, 0.0f);
    const size_t off = (c.n_fft - c.win_length) / 2u;
    for (uint32_t i = 0; i < c.win_length; ++i) {
        impl_->stft_win[off + i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(c.win_length))));
    }

    return true;
}

void ApBweModel::unload() { impl_->unload(); }
bool ApBweModel::is_loaded() const noexcept { return impl_->backend != nullptr && impl_->wbuf != nullptr; }
const ApBweConfig & ApBweModel::config() const noexcept { return impl_->cfg; }
const std::string & ApBweModel::backend_name() const noexcept { return impl_->backend_name_str; }
void * ApBweModel::raw_backend() const noexcept { return impl_->backend; }
size_t ApBweModel::weight_bytes() const noexcept { return impl_->total_w_bytes; }

void ApBweModel::set_shared_allocr(void * shared) noexcept {
    impl_->graph.reset();
    impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}

float ApBweModel::detect_cutoff_hz(std::span<const float> audio_48k, uint32_t sr) {
    if (audio_48k.size() < 2048 || sr < 8000) return 3880.0f;
    RealFftPlan plan;
    constexpr int kFft = 1024;
    plan.init(kFft);
    const int n_bins = kFft / 2 + 1;
    std::vector<float> win(kFft);
    for (int i = 0; i < kFft; ++i) win[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / kFft)));

    std::vector<double> avg_pow(static_cast<size_t>(n_bins), 0.0);
    std::vector<float> frame(kFft), re(static_cast<size_t>(n_bins)), im(static_cast<size_t>(n_bins));
    std::vector<float> z_re(kFft / 2), z_im(kFft / 2);

    const size_t step = std::max<size_t>(kFft, audio_48k.size() / 64);
    int count = 0;
    for (size_t pos = 0; pos + kFft <= audio_48k.size(); pos += step) {
        for (int i = 0; i < kFft; ++i) frame[static_cast<size_t>(i)] = audio_48k[pos + static_cast<size_t>(i)] * win[static_cast<size_t>(i)];
        plan.rfft(frame.data(), re.data(), im.data(), z_re.data(), z_im.data());
        for (int b = 0; b < n_bins; ++b) {
            avg_pow[static_cast<size_t>(b)] += static_cast<double>(re[static_cast<size_t>(b)] * re[static_cast<size_t>(b)] +
                                                                   im[static_cast<size_t>(b)] * im[static_cast<size_t>(b)]);
        }
        ++count;
    }
    if (count == 0) return 3880.0f;

    // Speech reference band energy: 300..3000 Hz
    const float bin_hz = static_cast<float>(sr) / static_cast<float>(kFft);
    const int b_ref_lo = std::max(1, static_cast<int>(std::lround(300.0f / bin_hz)));
    const int b_ref_hi = std::min(n_bins - 1, static_cast<int>(std::lround(3000.0f / bin_hz)));
    double ref_e = 0.0;
    for (int b = b_ref_lo; b <= b_ref_hi; ++b) ref_e += avg_pow[static_cast<size_t>(b)];
    ref_e /= static_cast<double>(b_ref_hi - b_ref_lo + 1);
    const double ref_db = 10.0 * std::log10(ref_e + 1e-18);

    // Scan downward from 18 kHz to 3 kHz to find the highest 5-bin band still within -42 dB of speech core
    const int b_top = std::min(n_bins - 3, static_cast<int>(std::lround(18000.0f / bin_hz)));
    const int b_bot = std::max(3, static_cast<int>(std::lround(3000.0f / bin_hz)));
    for (int b = b_top; b >= b_bot; --b) {
        double loc = 0.0;
        for (int d = -2; d <= 2; ++d) loc += avg_pow[static_cast<size_t>(b + d)];
        const double loc_db = 10.0 * std::log10(loc / 5.0 + 1e-18);
        if (loc_db >= ref_db - 42.0) {
            return std::clamp(static_cast<float>(b) * bin_hz * 0.96f, 3200.0f, 16000.0f);
        }
    }
    return 3500.0f;
}

ApBweResult ApBweModel::enhance_mono(
    std::span<const float> audio,
    uint32_t               input_sample_rate,
    ApBweOptions           opts)
{
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();

    ApBweResult res;
    res.sample_rate = impl_->cfg.sample_rate;
    res.channels    = 1;
    if (!is_loaded() || audio.empty()) return res;

    std::vector<float> x48 = resample_to_48k(audio, input_sample_rate, impl_->cfg.sample_rate);
    const size_t N = x48.size();
    for (float & v : x48) v = std::clamp(v, -1.0f, 1.0f);

    float cutoff = opts.cutoff_hz;
    if (cutoff < 0.0f) {
        cutoff = detect_cutoff_hz(x48, impl_->cfg.sample_rate);
    } else if (cutoff == 0.0f) {
        cutoff = impl_->cfg.default_cutoff_hz;
    }
    res.effective_cutoff = cutoff;

    const size_t chunk_len   = std::max<size_t>(impl_->cfg.n_fft * 4u, static_cast<size_t>(std::llround(std::max(1.0f, opts.chunk_seconds) * impl_->cfg.sample_rate)));
    const size_t overlap_len = std::min<size_t>(chunk_len / 3u, static_cast<size_t>(std::llround(std::max(0.05f, opts.overlap_seconds) * impl_->cfg.sample_rate)));
    const size_t hop_len     = std::max<size_t>(impl_->cfg.hop_length * 16u, chunk_len - overlap_len);

    if (N <= chunk_len) {
        res.chunks = 1;
        const float * ptrs[1] = { x48.data() };
        std::vector<float> outs[2];
        if (!impl_->run_chunk(ptrs, 1, N, cutoff, opts, outs, res.stft_ms, res.neural_ms, res.istft_ms)) {
            return res;
        }
        res.left_48k = std::move(outs[0]);
    } else {
        std::vector<double> acc(N, 0.0), wsum(N, 0.0);
        const size_t fade = chunk_len > hop_len ? (chunk_len - hop_len) : 0;
        std::vector<double> win(chunk_len, 1.0);
        if (fade > 0) {
            for (size_t i = 0; i < fade; ++i) {
                const double r = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, fade - 1))));
                win[i] = r;
                win[chunk_len - 1 - i] = r;
            }
        }
        size_t pos = 0;
        while (pos < N) {
            const size_t end    = std::min(N, pos + chunk_len);
            const size_t seg_n  = end - pos;
            const float * ptrs[1] = { x48.data() + pos };
            std::vector<float> outs[2];
            if (!impl_->run_chunk(ptrs, 1, seg_n, cutoff, opts, outs, res.stft_ms, res.neural_ms, res.istft_ms)) {
                break;
            }
            ++res.chunks;
            for (size_t i = 0; i < seg_n; ++i) {
                double w = (i < win.size()) ? win[i] : 1.0;
                if (pos == 0 && i < fade) w = 1.0;
                if (end == N && i + std::min(fade, seg_n) >= seg_n) w = 1.0;
                acc[pos + i]  += static_cast<double>(outs[0][i]) * w;
                wsum[pos + i] += w;
            }
            if (end == N) break;
            pos += hop_len;
        }
        res.left_48k.resize(N);
        for (size_t i = 0; i < N; ++i) {
            res.left_48k[i] = wsum[i] > 1e-8 ? static_cast<float>(acc[i] / wsum[i]) : 0.0f;
        }
    }

    if (opts.soft_limit) {
        for (float & v : res.left_48k) {
            if (std::abs(v) > 0.92f) {
                const float s = v >= 0.0f ? 1.0f : -1.0f;
                v = s * (0.92f + 0.06f * std::tanh((std::abs(v) - 0.92f) / 0.06f));
            }
        }
    } else {
        for (float & v : res.left_48k) v = std::clamp(v, -1.0f, 1.0f);
    }

    const auto t_end = clk::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double audio_ms = 1000.0 * static_cast<double>(N) / static_cast<double>(impl_->cfg.sample_rate);
    res.rtf = res.total_ms > 0.0 ? (audio_ms / res.total_ms) : 0.0;
    return res;
}

ApBweResult ApBweModel::enhance_stereo(
    std::span<const float> left,
    std::span<const float> right,
    uint32_t               input_sample_rate,
    ApBweOptions           opts)
{
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();

    ApBweResult res;
    res.sample_rate = impl_->cfg.sample_rate;
    res.channels    = 2;
    if (!is_loaded() || left.empty() || left.size() != right.size()) return res;

    std::vector<float> l48 = resample_to_48k(left,  input_sample_rate, impl_->cfg.sample_rate);
    std::vector<float> r48 = resample_to_48k(right, input_sample_rate, impl_->cfg.sample_rate);
    const size_t N = l48.size();
    for (size_t i = 0; i < N; ++i) {
        l48[i] = std::clamp(l48[i], -1.0f, 1.0f);
        r48[i] = std::clamp(r48[i], -1.0f, 1.0f);
    }

    // Optional Mid/Side phase-coherent stereo mode: keeps centered voices locked in the middle
    std::vector<float> ch0(N), ch1(N);
    if (opts.stereo_mid_side) {
        for (size_t i = 0; i < N; ++i) {
            ch0[i] = (l48[i] + r48[i]) * kSqrt2Inv; // Mid
            ch1[i] = (l48[i] - r48[i]) * kSqrt2Inv; // Side
        }
    } else {
        ch0 = l48;
        ch1 = r48;
    }

    float cutoff = opts.cutoff_hz;
    if (cutoff < 0.0f) {
        std::vector<float> mono_probe(N);
        for (size_t i = 0; i < N; ++i) mono_probe[i] = 0.5f * (l48[i] + r48[i]);
        cutoff = detect_cutoff_hz(mono_probe, impl_->cfg.sample_rate);
    } else if (cutoff == 0.0f) {
        cutoff = impl_->cfg.default_cutoff_hz;
    }
    res.effective_cutoff = cutoff;

    const size_t chunk_len   = std::max<size_t>(impl_->cfg.n_fft * 4u, static_cast<size_t>(std::llround(std::max(1.0f, opts.chunk_seconds) * impl_->cfg.sample_rate)));
    const size_t overlap_len = std::min<size_t>(chunk_len / 3u, static_cast<size_t>(std::llround(std::max(0.05f, opts.overlap_seconds) * impl_->cfg.sample_rate)));
    const size_t hop_len     = std::max<size_t>(impl_->cfg.hop_length * 16u, chunk_len - overlap_len);

    std::vector<float> y0, y1;
    if (N <= chunk_len) {
        res.chunks = 1;
        const float * ptrs[2] = { ch0.data(), ch1.data() };
        std::vector<float> outs[2];
        if (!impl_->run_chunk(ptrs, 2, N, cutoff, opts, outs, res.stft_ms, res.neural_ms, res.istft_ms)) {
            return res;
        }
        y0 = std::move(outs[0]);
        y1 = std::move(outs[1]);
    } else {
        std::vector<double> acc0(N, 0.0), acc1(N, 0.0), wsum(N, 0.0);
        const size_t fade = chunk_len > hop_len ? (chunk_len - hop_len) : 0;
        std::vector<double> win(chunk_len, 1.0);
        if (fade > 0) {
            for (size_t i = 0; i < fade; ++i) {
                const double r = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, fade - 1))));
                win[i] = r;
                win[chunk_len - 1 - i] = r;
            }
        }
        size_t pos = 0;
        while (pos < N) {
            const size_t end   = std::min(N, pos + chunk_len);
            const size_t seg_n = end - pos;
            const float * ptrs[2] = { ch0.data() + pos, ch1.data() + pos };
            std::vector<float> outs[2];
            if (!impl_->run_chunk(ptrs, 2, seg_n, cutoff, opts, outs, res.stft_ms, res.neural_ms, res.istft_ms)) {
                break;
            }
            ++res.chunks;
            for (size_t i = 0; i < seg_n; ++i) {
                double w = (i < win.size()) ? win[i] : 1.0;
                if (pos == 0 && i < fade) w = 1.0;
                if (end == N && i + std::min(fade, seg_n) >= seg_n) w = 1.0;
                acc0[pos + i] += static_cast<double>(outs[0][i]) * w;
                acc1[pos + i] += static_cast<double>(outs[1][i]) * w;
                wsum[pos + i] += w;
            }
            if (end == N) break;
            pos += hop_len;
        }
        y0.resize(N);
        y1.resize(N);
        for (size_t i = 0; i < N; ++i) {
            const double inv = wsum[i] > 1e-8 ? (1.0 / wsum[i]) : 1.0;
            y0[i] = static_cast<float>(acc0[i] * inv);
            y1[i] = static_cast<float>(acc1[i] * inv);
        }
    }

    res.left_48k.resize(N);
    res.right_48k.resize(N);
    if (opts.stereo_mid_side) {
        for (size_t i = 0; i < N; ++i) {
            res.left_48k[i]  = (y0[i] + y1[i]) * kSqrt2Inv;
            res.right_48k[i] = (y0[i] - y1[i]) * kSqrt2Inv;
        }
    } else {
        res.left_48k  = std::move(y0);
        res.right_48k = std::move(y1);
    }

    if (opts.soft_limit) {
        auto soft = [](float v) {
            if (std::abs(v) <= 0.92f) return v;
            const float s = v >= 0.0f ? 1.0f : -1.0f;
            return s * (0.92f + 0.06f * std::tanh((std::abs(v) - 0.92f) / 0.06f));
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

} // namespace llama_voice
