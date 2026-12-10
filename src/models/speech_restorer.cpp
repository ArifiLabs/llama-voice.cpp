#include "llama_voice/speech_restorer.hpp"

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
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace llama_voice {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint32_t get_u32_kv(const gguf_context * ctx, const char * key, uint32_t def) {
    const int64_t idx = gguf_find_key(ctx, key);
    return idx < 0 ? def : gguf_get_val_u32(ctx, idx);
}

inline float get_f32_kv(const gguf_context * ctx, const char * key, float def) {
    const int64_t idx = gguf_find_key(ctx, key);
    return idx < 0 ? def : gguf_get_val_f32(ctx, idx);
}

inline ggml_tensor * layer_norm_1e6(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f), w), b);
}

// Fast iterative radix-2 complex FFT / IFFT (power-of-two N)
void fft_radix2(std::vector<float> & re, std::vector<float> & im, bool inverse) {
    const size_t n = re.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t half = len >> 1;
        const double ang  = sign * 2.0 * kPi / static_cast<double>(len);
        const float wlen_r = static_cast<float>(std::cos(ang));
        const float wlen_i = static_cast<float>(std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (size_t j = 0; j < half; ++j) {
                const float ur = re[i + j];
                const float ui = im[i + j];
                const float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                const float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j]        = ur + vr;
                im[i + j]        = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                const float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

// Precomputed half-size real-FFT plan (M = N/2 complex radix-2 FFT + unpack/pack tables).
// Cuts STFT/ISTFT FFT FLOPs in half and removes all inner-loop trig calls (100% exact FP32).
struct RealFftPlan {
    int n    = 0;
    int half = 0; // M = N / 2
    std::vector<int>   bitrev;
    std::vector<float> tw_re;     // [M / 2] for M-pt FFT
    std::vector<float> tw_im;
    std::vector<float> unpack_re; // [M / 2 + 1] cos(2*pi*k/N)
    std::vector<float> unpack_im; // [M / 2 + 1] sin(2*pi*k/N)

    void init(int n_fft) {
        n    = n_fft;
        half = n_fft / 2;
        bitrev.assign(static_cast<size_t>(half), 0);
        int bits = 0;
        while ((1 << bits) < half) ++bits;
        for (int i = 0; i < half; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) {
                r = (r << 1) | ((i >> b) & 1);
            }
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

    // Forward real FFT: x[0..N-1] -> out_re[0..N/2], out_im[0..N/2]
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

    // Inverse real FFT: in_re[0..N/2], in_im[0..N/2] -> out_x[0..N-1] (normalized by 1/N)
    void irfft(const float * in_re, const float * in_im, float * out_x, float * z_re, float * z_im) const {
        const int M = half;
        // Pack Z[k] = 0.5 * ((X[k] + conj(X[M-k])) + i * W_k* * (X[k] - conj(X[M-k])))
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
            // Multiply (dr + i*di) by i * exp(+i*2*pi*k/N) = (-sin + i*cos) where unpack_im = -sin, unpack_re = cos
            const float cr  = unpack_re[static_cast<size_t>(k)];
            const float ns  = unpack_im[static_cast<size_t>(k)]; // -sin(2*pi*k/N)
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

// High-quality windowed-sinc resampler (Hann-windowed 24-tap sinc, polyphase fast-path for integer ratios) to 48 kHz
std::vector<float> resample_to_48k(std::span<const float> in, uint32_t in_sr, uint32_t out_sr) {
    if (in.empty() || in_sr == out_sr) {
        return std::vector<float>(in.begin(), in.end());
    }
    const double ratio = static_cast<double>(out_sr) / static_cast<double>(in_sr);
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(in.size()) * ratio));
    std::vector<float> out(out_n, 0.0f);
    const double cutoff = std::min(1.0, ratio) * 0.96;
    constexpr int kHalf = 12;
    // Fast polyphase table for exact integer upsampling (e.g. 16->48 kHz = 3x, 24->48 kHz = 2x, 8->48 kHz = 6x)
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
                const double w = sinc * win * cutoff;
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
    for (size_t i = 0; i < out_n; ++i) {
        const double src_pos = static_cast<double>(i) / ratio;
        const int center = static_cast<int>(std::floor(src_pos));
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -kHalf + 1; k <= kHalf; ++k) {
            const int idx = center + k;
            if (idx < 0 || idx >= static_cast<int>(in.size())) continue;
            const double d = src_pos - static_cast<double>(idx);
            const double x = d * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double win  = 0.5 * (1.0 + std::cos(kPi * d / static_cast<double>(kHalf)));
            const double w = sinc * win * cutoff;
            acc  += static_cast<double>(in[static_cast<size_t>(idx)]) * w;
            wsum += w;
        }
        out[i] = wsum > 1e-9 ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

// FastLRMerge (exact C++20 port of LavaSR Linkwitz-Riley cubic Hermite frequency crossover)
void fast_lr_merge(std::vector<float> & pred, const std::vector<float> & orig,
                   uint32_t sr, float cutoff_hz, int transition_bins) {
    const size_t N = std::min(pred.size(), orig.size());
    if (N == 0 || cutoff_hz <= 0.0f) return;
    size_t nfft = 1;
    while (nfft < N) nfft <<= 1;

    std::vector<float> re1(nfft, 0.0f), im1(nfft, 0.0f);
    std::vector<float> re2(nfft, 0.0f), im2(nfft, 0.0f);
    std::memcpy(re1.data(), pred.data(), N * sizeof(float));
    std::memcpy(re2.data(), orig.data(), N * sizeof(float));

    fft_radix2(re1, im1, false);
    fft_radix2(re2, im2, false);

    const size_t n_bins = nfft / 2u + 1u;
    // Scale transition_bins proportionally when zero-padded to power-of-two nfft
    const int eff_trans = std::max(8, static_cast<int>(std::llround(
        static_cast<double>(transition_bins) * static_cast<double>(nfft) / static_cast<double>(N))));
    const int cutoff_bin = static_cast<int>((static_cast<double>(cutoff_hz) / (static_cast<double>(sr) * 0.5)) * static_cast<double>(n_bins));
    const int half = eff_trans / 2;
    const int s0 = std::max(0, cutoff_bin - half);
    const int s1 = std::min(static_cast<int>(n_bins), cutoff_bin + half);
    const int span = std::max(1, s1 - s0);

    for (size_t b = 0; b < n_bins; ++b) {
        float m = 1.0f;
        if (static_cast<int>(b) < s0) {
            m = 0.0f;
        } else if (static_cast<int>(b) < s1) {
            const float t = static_cast<float>(static_cast<int>(b) - s0) / static_cast<float>(span);
            m = 3.0f * t * t - 2.0f * t * t * t;
        }
        const float mr = re2[b] + (re1[b] - re2[b]) * m;
        const float mi = im2[b] + (im1[b] - im2[b]) * m;
        re2[b] = mr;
        im2[b] = mi;
        if (b > 0 && b < nfft / 2u) {
            re2[nfft - b] =  mr;
            im2[nfft - b] = -mi;
        }
    }

    fft_radix2(re2, im2, true);
    pred.assign(re2.begin(), re2.begin() + static_cast<ptrdiff_t>(N));
}

struct ConvNeXtWeights {
    ggml_tensor * dw_w  = nullptr, * dw_b  = nullptr;
    ggml_tensor * norm_w = nullptr, * norm_b = nullptr;
    ggml_tensor * pw1_w = nullptr, * pw1_b = nullptr;
    ggml_tensor * pw2_w = nullptr, * pw2_b = nullptr;
    ggml_tensor * gamma = nullptr;
};

} // namespace

struct SpeechRestorerModel::Impl {
    SpeechRestorerConfig  cfg;
    ggml_backend_t        backend       = nullptr;
    bool                  owns_backend  = false;
    std::string           bname         = "none";
    ggml_context *        wctx          = nullptr;
    ggml_backend_buffer_t wbuf          = nullptr;
    ggml_gallocr_t        own_allocr    = nullptr;
    ggml_gallocr_t        shared_allocr = nullptr;
    size_t                wbytes        = 0;

    // Host STFT/Mel/ISTFT tables + precomputed fast DSP plans
    std::vector<float> stft_win;  // [2048]
    std::vector<float> istft_win; // [2048]
    std::vector<float> istft_w2;  // [2048] istft_win^2
    std::vector<float> mel_fb;    // [80 * 1025]
    std::vector<int>   mel_lo;    // [80] first non-zero bin per mel band
    std::vector<int>   mel_hi;    // [80] past-the-end non-zero bin per mel band
    RealFftPlan        rfft_plan;
    bool               windows_match = false;
    int                dsp_threads   = 4;

    // Backbone + Head weights
    ggml_tensor * embed_w      = nullptr, * embed_b      = nullptr;
    ggml_tensor * norm_w       = nullptr, * norm_b       = nullptr;
    std::vector<ConvNeXtWeights> blocks;
    ggml_tensor * final_norm_w = nullptr, * final_norm_b = nullptr;
    ggml_tensor * head_w       = nullptr, * head_b       = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (own_allocr) { ggml_gallocr_free(own_allocr); own_allocr = nullptr; }
        if (wbuf) { ggml_backend_buffer_free(wbuf); wbuf = nullptr; }
        if (wctx) { ggml_free(wctx); wctx = nullptr; }
        if (backend && owns_backend) { ggml_backend_free(backend); }
        blocks.clear();
        stft_win.clear();
        istft_win.clear();
        istft_w2.clear();
        mel_fb.clear();
        mel_lo.clear();
        mel_hi.clear();
        windows_match = false;
        backend      = nullptr;
        owns_backend = false;
        bname        = "none";
        wbytes       = 0;
    }

    ggml_gallocr_t active_allocr() {
        if (shared_allocr) return shared_allocr;
        if (!own_allocr) {
            own_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        return own_allocr;
    }

    // Run Vocos on a single <= 12 s 48 kHz segment.
    // When inline_lr_cutoff_hz > 0 and stft_win == istft_win, performs Linkwitz-Riley crossover directly
    // in the existing 2048-pt STFT domain (~0.05 ms vs 15-20 ms full-clip FFT, kill-switch: GGML_ARIFI_LAVASR_STFT_LR=0).
    std::vector<float> run_vocos_chunk(
        const std::vector<float> & x_48k,
        double & stft_ms,
        double & neural_ms,
        double & istft_ms,
        float    inline_lr_cutoff_hz = 0.0f,
        int      inline_lr_trans_bins = 256) {

        const int N      = static_cast<int>(x_48k.size());
        const int n_fft  = static_cast<int>(cfg.n_fft);      // 2048
        const int hop    = static_cast<int>(cfg.hop_length); // 512
        const int pad    = (n_fft - hop) / 2;                // 768
        const int n_bins = n_fft / 2 + 1;                    // 1025
        const int n_mels = static_cast<int>(cfg.n_mels);     // 80

        const char * env_fast = std::getenv("GGML_ARIFI_LAVASR_FAST_DSP");
        const bool fast_dsp = !(env_fast && std::strcmp(env_fast, "0") == 0) && (rfft_plan.n == n_fft);
        const bool do_stft_lr = (inline_lr_cutoff_hz > 0.0f) && windows_match;

        const auto t0 = std::chrono::steady_clock::now();

        // Reflect padding matching torch.nn.functional.pad(x, (pad, pad), mode="reflect")
        const int N_pad = N + 2 * pad;
        std::vector<float> xp(static_cast<size_t>(N_pad), 0.0f);
        auto reflect_idx = [&](int idx) -> int {
            if (N <= 1) return 0;
            while (idx < 0 || idx >= N) {
                if (idx < 0)  idx = -idx;
                if (idx >= N) idx = 2 * (N - 1) - idx;
            }
            return idx;
        };
        for (int i = 0; i < pad; ++i) {
            xp[static_cast<size_t>(i)] = x_48k[static_cast<size_t>(reflect_idx(i - pad))];
        }
        std::memcpy(xp.data() + static_cast<size_t>(pad), x_48k.data(), static_cast<size_t>(N) * sizeof(float));
        for (int i = 0; i < pad; ++i) {
            xp[static_cast<size_t>(pad + N + i)] = x_48k[static_cast<size_t>(reflect_idx(N + i))];
        }

        const int T = (N_pad - n_fft) / hop + 1;
        if (T <= 0) return x_48k;

        // Precompute STFT-domain Linkwitz-Riley crossover mask if active (matches full-clip Hz cutoff & transition)
        int lr_s0 = 0, lr_s1 = 0;
        std::vector<float> lr_mask;
        std::vector<float> orig_low_re, orig_low_im;
        if (do_stft_lr) {
            const double hz_per_bin = static_cast<double>(cfg.sample_rate) / static_cast<double>(n_fft);
            const double c_bin      = static_cast<double>(inline_lr_cutoff_hz) / hz_per_bin;
            const double trans_hz   = (static_cast<double>(inline_lr_trans_bins) / static_cast<double>(std::max(N, 1))) *
                                      static_cast<double>(cfg.sample_rate);
            const double half_w     = std::max(1.5, 0.5 * trans_hz / hz_per_bin);
            lr_s0 = std::clamp(static_cast<int>(std::floor(c_bin - half_w)), 0, n_bins);
            lr_s1 = std::clamp(static_cast<int>(std::ceil(c_bin + half_w)), lr_s0 + 1, n_bins);
            lr_mask.resize(static_cast<size_t>(lr_s1), 0.0f);
            const double span = std::max(1e-6, static_cast<double>(lr_s1 - lr_s0));
            for (int b = lr_s0; b < lr_s1; ++b) {
                const double t = std::clamp((static_cast<double>(b) - static_cast<double>(lr_s0)) / span, 0.0, 1.0);
                lr_mask[static_cast<size_t>(b)] = static_cast<float>(3.0 * t * t - 2.0 * t * t * t);
            }
            orig_low_re.resize(static_cast<size_t>(T) * static_cast<size_t>(lr_s1));
            orig_low_im.resize(static_cast<size_t>(T) * static_cast<size_t>(lr_s1));
        }

        // Mel spectrogram [n_mels, T] stored row-major as GGML [T, n_mels] for ggml_conv_1d!
        std::vector<float> mel_host(static_cast<size_t>(n_mels) * static_cast<size_t>(T), 0.0f);

        auto stft_worker = [&](int f_begin, int f_end) {
            if (fast_dsp) {
                std::vector<float> win_x(static_cast<size_t>(n_fft));
                std::vector<float> z_re(static_cast<size_t>(n_fft / 2)), z_im(static_cast<size_t>(n_fft / 2));
                std::vector<float> f_re(static_cast<size_t>(n_bins)), f_im(static_cast<size_t>(n_bins));
                std::vector<float> mag(static_cast<size_t>(n_bins));
                const float * sw = stft_win.data();
                for (int f = f_begin; f < f_end; ++f) {
                    const float * seg = xp.data() + static_cast<size_t>(f * hop);
                    for (int k = 0; k < n_fft; ++k) win_x[static_cast<size_t>(k)] = seg[k] * sw[k];
                    rfft_plan.rfft(win_x.data(), f_re.data(), f_im.data(), z_re.data(), z_im.data());
                    if (do_stft_lr) {
                        const size_t base = static_cast<size_t>(f) * static_cast<size_t>(lr_s1);
                        std::memcpy(orig_low_re.data() + base, f_re.data(), static_cast<size_t>(lr_s1) * sizeof(float));
                        std::memcpy(orig_low_im.data() + base, f_im.data(), static_cast<size_t>(lr_s1) * sizeof(float));
                    }
                    for (int b = 0; b < n_bins; ++b) {
                        const float rr = f_re[static_cast<size_t>(b)];
                        const float ii = f_im[static_cast<size_t>(b)];
                        mag[static_cast<size_t>(b)] = std::sqrt(rr * rr + ii * ii);
                    }
                    for (int m = 0; m < n_mels; ++m) {
                        const float * fb = mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
                        const int blo = mel_lo[static_cast<size_t>(m)];
                        const int bhi = mel_hi[static_cast<size_t>(m)];
                        float acc = 0.0f;
                        for (int b = blo; b < bhi; ++b) acc += fb[b] * mag[static_cast<size_t>(b)];
                        mel_host[static_cast<size_t>(m) * static_cast<size_t>(T) + static_cast<size_t>(f)] =
                            std::log(acc > 1e-7f ? acc : 1e-7f);
                    }
                }
            } else {
                std::vector<float> re(static_cast<size_t>(n_fft)), im(static_cast<size_t>(n_fft));
                std::vector<float> mag(static_cast<size_t>(n_bins));
                for (int f = f_begin; f < f_end; ++f) {
                    const float * seg = xp.data() + static_cast<size_t>(f * hop);
                    for (int k = 0; k < n_fft; ++k) {
                        re[static_cast<size_t>(k)] = seg[k] * stft_win[static_cast<size_t>(k)];
                        im[static_cast<size_t>(k)] = 0.0f;
                    }
                    fft_radix2(re, im, false);
                    if (do_stft_lr) {
                        const size_t base = static_cast<size_t>(f) * static_cast<size_t>(lr_s1);
                        std::memcpy(orig_low_re.data() + base, re.data(), static_cast<size_t>(lr_s1) * sizeof(float));
                        std::memcpy(orig_low_im.data() + base, im.data(), static_cast<size_t>(lr_s1) * sizeof(float));
                    }
                    for (int b = 0; b < n_bins; ++b) {
                        mag[static_cast<size_t>(b)] = std::sqrt(re[static_cast<size_t>(b)] * re[static_cast<size_t>(b)] +
                                                                im[static_cast<size_t>(b)] * im[static_cast<size_t>(b)]);
                    }
                    for (int m = 0; m < n_mels; ++m) {
                        const float * fb = mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
                        float acc = 0.0f;
                        for (int b = 0; b < n_bins; ++b) acc += fb[b] * mag[static_cast<size_t>(b)];
                        mel_host[static_cast<size_t>(m) * static_cast<size_t>(T) + static_cast<size_t>(f)] =
                            std::log(acc > 1e-7f ? acc : 1e-7f);
                    }
                }
            }
        };

        const int n_thr = (fast_dsp && T >= 32) ? std::clamp(dsp_threads, 1, 6) : 1;
        if (n_thr > 1) {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(n_thr - 1));
            for (int t = 1; t < n_thr; ++t) {
                const int fb = (t * T) / n_thr;
                const int fe = ((t + 1) * T) / n_thr;
                workers.emplace_back(stft_worker, fb, fe);
            }
            stft_worker(0, T / n_thr);
            for (auto & th : workers) th.join();
        } else {
            stft_worker(0, T);
        }

        const auto t1 = std::chrono::steady_clock::now();
        stft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Build GGML Vocos graph: embed Conv1d -> LN -> 8x ConvNeXt -> final LN -> ISTFTHead Linear
        const int D = static_cast<int>(cfg.dim);
        const size_t n_nodes_est = 64u + cfg.num_layers * 20u;
        const size_t ctx_mem = ggml_tensor_overhead() * n_nodes_est + ggml_graph_overhead_custom(n_nodes_est, false) + 128u * 1024u;
        std::vector<uint8_t> gmem(ctx_mem);
        ggml_context * gctx = ggml_init({ctx_mem, gmem.data(), /*no_alloc=*/true});
        if (!gctx) throw std::runtime_error("SpeechRestorerModel: ggml_init failed");
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_nodes_est, false);

        ggml_tensor * t_mel = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T, n_mels);
        ggml_set_input(t_mel);

        // embed Conv1d(80 -> 512, k=7, s=1, pad=3) -> [T, 512] -> transpose -> [512, T]
        ggml_tensor * x = ggml_conv_1d(gctx, embed_w, t_mel, 1, 3, 1);
        x = ggml_cont(gctx, ggml_transpose(gctx, x)); // [512, T]
        x = ggml_add(gctx, x, embed_b);
        x = layer_norm_1e6(gctx, x, norm_w, norm_b);

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const auto & blk = blocks[l];
            ggml_tensor * res = x;
            // Zero-copy CWHN depthwise Conv1d(k=7, pad=3, groups=512) matching cohere_asr.cpp
            ggml_tensor * x_cwhn = ggml_permute(gctx, ggml_reshape_4d(gctx, x, D, T, 1, 1), 2, 0, 1, 3);
            ggml_tensor * dw_k   = ggml_permute(gctx, ggml_reshape_4d(gctx, blk.dw_w, D, 1, 7, 1), 3, 2, 0, 1);
            ggml_tensor * h      = ggml_conv_2d_dw_direct(gctx, dw_k, x_cwhn, 1, 1, 3, 0, 1, 1);
            h = ggml_reshape_2d(gctx, ggml_permute(gctx, h, 1, 2, 0, 3), D, T);
            h = ggml_add(gctx, h, blk.dw_b);
            h = layer_norm_1e6(gctx, h, blk.norm_w, blk.norm_b);
            h = ggml_gelu_erf(gctx, ggml_add(gctx, ggml_mul_mat(gctx, blk.pw1_w, h), blk.pw1_b));
            h = ggml_add(gctx, ggml_mul_mat(gctx, blk.pw2_w, h), blk.pw2_b);
            h = ggml_mul(gctx, h, blk.gamma);
            x = ggml_add(gctx, res, h);
        }

        x = layer_norm_1e6(gctx, x, final_norm_w, final_norm_b);
        ggml_tensor * out = ggml_add(gctx, ggml_mul_mat(gctx, head_w, x), head_b); // [2050, T]
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t ga = active_allocr();
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            ggml_free(gctx);
            throw std::runtime_error("SpeechRestorerModel: ggml_gallocr_alloc_graph failed");
        }
        ggml_backend_tensor_set(t_mel, mel_host.data(), 0, mel_host.size() * sizeof(float));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx);
            throw std::runtime_error("SpeechRestorerModel: ggml_backend_graph_compute failed");
        }

        std::vector<float> head_out(static_cast<size_t>(2 * n_bins) * static_cast<size_t>(T));
        ggml_backend_tensor_get(out, head_out.data(), 0, head_out.size() * sizeof(float));
        ggml_free(gctx);

        const auto t2 = std::chrono::steady_clock::now();
        neural_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

        // ISTFTHead (padding="same", exact overlap-add normalized by istft_win^2)
        // Optionally fuses Linkwitz-Riley low-band crossover directly in the STFT spectrum (~0.05 ms!).
        const int T_out = (T - 1) * hop + n_fft;
        std::vector<float> y(static_cast<size_t>(T_out), 0.0f);
        std::vector<float> wsum(static_cast<size_t>(T_out), 0.0f);
        const float * w2_ptr = istft_w2.data();
        const float * iw_ptr = istft_win.data();

        auto fill_frame_spec = [&](int f, float * s_re, float * s_im) {
            const float * col = head_out.data() + static_cast<size_t>(f) * static_cast<size_t>(2 * n_bins);
            int b_start = 0;
            if (do_stft_lr) {
                const size_t base = static_cast<size_t>(f) * static_cast<size_t>(lr_s1);
                const float * ore = orig_low_re.data() + base;
                const float * oim = orig_low_im.data() + base;
                if (lr_s0 > 0) {
                    std::memcpy(s_re, ore, static_cast<size_t>(lr_s0) * sizeof(float));
                    std::memcpy(s_im, oim, static_cast<size_t>(lr_s0) * sizeof(float));
                }
                for (int b = lr_s0; b < lr_s1; ++b) {
                    const float mag_v = std::min(1e3f, std::exp(std::clamp(col[b], -30.0f, 10.0f)));
                    const float ph    = col[n_bins + b];
                    const float pr    = mag_v * std::cos(ph);
                    const float pi    = mag_v * std::sin(ph);
                    const float m     = lr_mask[static_cast<size_t>(b)];
                    s_re[b] = ore[b] + (pr - ore[b]) * m;
                    s_im[b] = oim[b] + (pi - oim[b]) * m;
                }
                b_start = lr_s1;
            }
            for (int b = b_start; b < n_bins; ++b) {
                const float mag_v = std::min(1e3f, std::exp(std::clamp(col[b], -30.0f, 10.0f)));
                const float ph    = col[n_bins + b];
                s_re[b] = mag_v * std::cos(ph);
                s_im[b] = mag_v * std::sin(ph);
            }
        };

        if (fast_dsp) {
            // Precompute wsum once (depends only on window^2, ~0.05 ms)
            for (int f = 0; f < T; ++f) {
                const size_t off = static_cast<size_t>(f * hop);
                for (int k = 0; k < n_fft; ++k) wsum[off + static_cast<size_t>(k)] += w2_ptr[k];
            }
            if (n_thr > 1) {
                std::vector<std::vector<float>> part_y(static_cast<size_t>(n_thr));
                std::vector<int> part_off(static_cast<size_t>(n_thr), 0);
                auto istft_worker = [&](int tid, int fb, int fe) {
                    if (fb >= fe) return;
                    const int base_off = fb * hop;
                    const int span_len = (fe - 1 - fb) * hop + n_fft;
                    part_off[static_cast<size_t>(tid)] = base_off;
                    auto & py = part_y[static_cast<size_t>(tid)];
                    py.assign(static_cast<size_t>(span_len), 0.0f);
                    std::vector<float> s_re(static_cast<size_t>(n_bins)), s_im(static_cast<size_t>(n_bins));
                    std::vector<float> z_re(static_cast<size_t>(n_fft / 2)), z_im(static_cast<size_t>(n_fft / 2));
                    std::vector<float> frame_x(static_cast<size_t>(n_fft));
                    for (int f = fb; f < fe; ++f) {
                        fill_frame_spec(f, s_re.data(), s_im.data());
                        rfft_plan.irfft(s_re.data(), s_im.data(), frame_x.data(), z_re.data(), z_im.data());
                        const size_t loc = static_cast<size_t>((f - fb) * hop);
                        for (int k = 0; k < n_fft; ++k) py[loc + static_cast<size_t>(k)] += frame_x[static_cast<size_t>(k)] * iw_ptr[k];
                    }
                };
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_thr - 1));
                for (int t = 1; t < n_thr; ++t) {
                    workers.emplace_back(istft_worker, t, (t * T) / n_thr, ((t + 1) * T) / n_thr);
                }
                istft_worker(0, 0, T / n_thr);
                for (auto & th : workers) th.join();
                for (int t = 0; t < n_thr; ++t) {
                    const auto & py = part_y[static_cast<size_t>(t)];
                    const size_t bo = static_cast<size_t>(part_off[static_cast<size_t>(t)]);
                    for (size_t i = 0; i < py.size(); ++i) y[bo + i] += py[i];
                }
            } else {
                std::vector<float> s_re(static_cast<size_t>(n_bins)), s_im(static_cast<size_t>(n_bins));
                std::vector<float> z_re(static_cast<size_t>(n_fft / 2)), z_im(static_cast<size_t>(n_fft / 2));
                std::vector<float> frame_x(static_cast<size_t>(n_fft));
                for (int f = 0; f < T; ++f) {
                    fill_frame_spec(f, s_re.data(), s_im.data());
                    rfft_plan.irfft(s_re.data(), s_im.data(), frame_x.data(), z_re.data(), z_im.data());
                    const size_t off = static_cast<size_t>(f * hop);
                    for (int k = 0; k < n_fft; ++k) y[off + static_cast<size_t>(k)] += frame_x[static_cast<size_t>(k)] * iw_ptr[k];
                }
            }
        } else {
            std::vector<float> re(static_cast<size_t>(n_fft)), im(static_cast<size_t>(n_fft));
            for (int f = 0; f < T; ++f) {
                fill_frame_spec(f, re.data(), im.data());
                for (int b = 1; b < n_fft / 2; ++b) {
                    re[static_cast<size_t>(n_fft - b)] =  re[static_cast<size_t>(b)];
                    im[static_cast<size_t>(n_fft - b)] = -im[static_cast<size_t>(b)];
                }
                fft_radix2(re, im, true);
                const size_t off = static_cast<size_t>(f * hop);
                for (int k = 0; k < n_fft; ++k) {
                    y[off + static_cast<size_t>(k)]    += re[static_cast<size_t>(k)] * iw_ptr[k];
                    wsum[off + static_cast<size_t>(k)] += w2_ptr[k];
                }
            }
        }

        std::vector<float> result(static_cast<size_t>(N), 0.0f);
        for (int i = 0; i < N; ++i) {
            const size_t idx = static_cast<size_t>(pad + i);
            const float denom = wsum[idx] > 1e-8f ? wsum[idx] : 1e-8f;
            result[static_cast<size_t>(i)] = y[idx] / denom;
        }
        const auto t3 = std::chrono::steady_clock::now();
        istft_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        return result;
    }
};

SpeechRestorerModel::SpeechRestorerModel() : impl_(std::make_unique<Impl>()) {}
SpeechRestorerModel::~SpeechRestorerModel() = default;
SpeechRestorerModel::SpeechRestorerModel(SpeechRestorerModel &&) noexcept = default;
SpeechRestorerModel & SpeechRestorerModel::operator=(SpeechRestorerModel &&) noexcept = default;

bool SpeechRestorerModel::is_loaded() const noexcept { return impl_ && impl_->wbuf != nullptr; }
const SpeechRestorerConfig & SpeechRestorerModel::config() const noexcept { return impl_->cfg; }
const std::string & SpeechRestorerModel::backend_name() const noexcept { return impl_->bname; }
void * SpeechRestorerModel::raw_backend() const noexcept { return impl_ ? impl_->backend : nullptr; }
size_t SpeechRestorerModel::weight_bytes() const noexcept { return impl_ ? impl_->wbytes : 0; }
void SpeechRestorerModel::set_shared_allocr(void * shared) noexcept {
    if (impl_) impl_->shared_allocr = static_cast<ggml_gallocr_t>(shared);
}
void SpeechRestorerModel::unload() {
    if (impl_) impl_->reset();
}

bool SpeechRestorerModel::load(const std::string & gguf_path, SpeechRestorerLoadOptions opts, std::string * err) {
    impl_->reset();
    if (opts.shared_backend) {
        impl_->backend      = static_cast<ggml_backend_t>(opts.shared_backend);
        impl_->owns_backend = false;
        impl_->bname        = ggml_backend_name(impl_->backend);
    } else {
        if (opts.use_vulkan) {
#ifdef LLAMA_VOICE_USE_CUDA
            if (!impl_->backend) impl_->backend = ggml_backend_cuda_init(opts.gpu_device);
#endif
#ifdef LLAMA_VOICE_USE_VULKAN
            if (!impl_->backend) impl_->backend = ggml_backend_vk_init(static_cast<size_t>(opts.gpu_device));
#endif
#ifdef LLAMA_VOICE_USE_METAL
            if (!impl_->backend) impl_->backend = ggml_backend_metal_init();
#endif
        }
        if (!impl_->backend) {
            impl_->backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(impl_->backend, std::max(1, opts.cpu_threads));
        }
        impl_->owns_backend = true;
        impl_->bname        = impl_->backend ? ggml_backend_name(impl_->backend) : "none";
    }
    if (!impl_->backend) {
        if (err) *err = "SpeechRestorerModel: failed to initialize backend";
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp{/*no_alloc=*/true, &meta_ctx};
    gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gctx || !meta_ctx) {
        if (err) *err = "SpeechRestorerModel: failed to open GGUF: " + gguf_path;
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }

    auto & c = impl_->cfg;
    c.sample_rate       = get_u32_kv(gctx, "restorer.sample_rate", 48000);
    c.n_fft             = get_u32_kv(gctx, "restorer.n_fft", 2048);
    c.hop_length        = get_u32_kv(gctx, "restorer.hop_length", 512);
    c.n_mels            = get_u32_kv(gctx, "restorer.n_mels", 80);
    c.dim               = get_u32_kv(gctx, "restorer.dim", 512);
    c.intermediate_dim  = get_u32_kv(gctx, "restorer.intermediate_dim", 1536);
    c.num_layers        = get_u32_kv(gctx, "restorer.num_layers", 8);
    c.default_cutoff_hz = get_f32_kv(gctx, "restorer.default_lr_cutoff_hz", 4000.0f);

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    const size_t wctx_sz = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 16u);
    impl_->wctx = ggml_init({wctx_sz, nullptr, /*no_alloc=*/true});
    if (!impl_->wctx) {
        if (err) *err = "SpeechRestorerModel: ggml_init(wctx) failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        if (std::strcmp(name, "stft.window") == 0 ||
            std::strcmp(name, "istft.window") == 0 ||
            std::strcmp(name, "mel.fb") == 0) {
            continue;
        }
        ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(impl_->wctx, src);
        ggml_set_name(dst, name);
    }

    impl_->wbuf = ggml_backend_alloc_ctx_tensors(impl_->wctx, impl_->backend);
    if (!impl_->wbuf) {
        if (err) *err = "SpeechRestorerModel: weight allocation failed";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }
    impl_->wbytes = ggml_backend_buffer_get_size(impl_->wbuf);

    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "SpeechRestorerModel: failed reopening GGUF";
        gguf_free(gctx);
        ggml_free(meta_ctx);
        impl_->reset();
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        const size_t off  = data_off + gguf_get_tensor_offset(gctx, i);
        const size_t sz   = gguf_get_tensor_size(gctx, i);
        auto read_host = [&](std::vector<float> & dst) {
            dst.resize(sz / sizeof(float));
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(sz));
        };
        if (std::strcmp(name, "stft.window") == 0)  { read_host(impl_->stft_win); continue; }
        if (std::strcmp(name, "istft.window") == 0) { read_host(impl_->istft_win); continue; }
        if (std::strcmp(name, "mel.fb") == 0)       { read_host(impl_->mel_fb); continue; }
        ggml_tensor * dst = ggml_get_tensor(impl_->wctx, name);
        if (!dst) continue;
        staging.resize(sz);
        ifs.seekg(static_cast<std::streamoff>(off));
        ifs.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(sz));
        // Transpose depthwise conv kernel [K=7, 1, C=512] -> CWHN [C=512, K=7] at load time for zero-copy ggml_conv_2d_dw_direct
        const std::string sname(name);
        if (sname.size() > 5 && sname.compare(sname.size() - 5, 5, ".dw.w") == 0 && dst->type == GGML_TYPE_F32) {
            const size_t K = static_cast<size_t>(dst->ne[0]); // 7
            const size_t C = static_cast<size_t>(dst->ne[2]); // 512
            const float * src_f = reinterpret_cast<const float *>(staging.data());
            std::vector<float> tr(K * C);
            for (size_t c = 0; c < C; ++c) {
                for (size_t k = 0; k < K; ++k) {
                    tr[k * C + c] = src_f[c * K + k];
                }
            }
            ggml_backend_tensor_set(dst, tr.data(), 0, tr.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(dst, staging.data(), 0, sz);
        }
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    auto req = [&](const std::string & nm) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(impl_->wctx, nm.c_str());
        if (!t && err) *err = "SpeechRestorerModel: missing tensor " + nm;
        return t;
    };

    impl_->embed_w      = req("embed.w");
    impl_->embed_b      = req("embed.b");
    impl_->norm_w       = req("norm.w");
    impl_->norm_b       = req("norm.b");
    impl_->final_norm_w = req("final_norm.w");
    impl_->final_norm_b = req("final_norm.b");
    impl_->head_w       = req("head.w");
    impl_->head_b       = req("head.b");

    impl_->blocks.resize(c.num_layers);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & blk = impl_->blocks[l];
        blk.dw_w   = req(p + "dw.w");   blk.dw_b   = req(p + "dw.b");
        blk.norm_w = req(p + "norm.w"); blk.norm_b = req(p + "norm.b");
        blk.pw1_w  = req(p + "pw1.w");  blk.pw1_b  = req(p + "pw1.b");
        blk.pw2_w  = req(p + "pw2.w");  blk.pw2_b  = req(p + "pw2.b");
        blk.gamma  = req(p + "gamma");
        if (!blk.dw_w || !blk.pw1_w || !blk.pw2_w || !blk.gamma) {
            impl_->reset();
            return false;
        }
    }

    if (!impl_->embed_w || !impl_->head_w ||
        impl_->stft_win.size() != c.n_fft || impl_->istft_win.size() != c.n_fft ||
        impl_->mel_fb.size() != c.n_mels * (c.n_fft / 2u + 1u)) {
        if (err && err->empty()) *err = "SpeechRestorerModel: incomplete GGUF weights or STFT tables";
        impl_->reset();
        return false;
    }

    // Precompute fast real-FFT plan, window^2, sparse mel bounds, and check window match for in-STFT LR merge
    impl_->dsp_threads = std::clamp(opts.cpu_threads, 1, 6);
    if ((c.n_fft & (c.n_fft - 1u)) == 0 && c.n_fft >= 4u) {
        impl_->rfft_plan.init(static_cast<int>(c.n_fft));
    }
    impl_->istft_w2.resize(c.n_fft);
    bool w_eq = true;
    for (uint32_t k = 0; k < c.n_fft; ++k) {
        impl_->istft_w2[k] = impl_->istft_win[k] * impl_->istft_win[k];
        if (std::abs(impl_->stft_win[k] - impl_->istft_win[k]) > 1e-4f) w_eq = false;
    }
    impl_->windows_match = w_eq;

    const int nb = static_cast<int>(c.n_fft / 2u + 1u);
    impl_->mel_lo.assign(c.n_mels, 0);
    impl_->mel_hi.assign(c.n_mels, nb);
    for (uint32_t m = 0; m < c.n_mels; ++m) {
        const float * row = impl_->mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(nb);
        int lo = 0;
        while (lo < nb && row[lo] == 0.0f) ++lo;
        int hi = nb;
        while (hi > lo && row[hi - 1] == 0.0f) --hi;
        impl_->mel_lo[m] = lo;
        impl_->mel_hi[m] = hi;
    }
    return true;
}

SpeechRestoreResult SpeechRestorerModel::restore(
    std::span<const float> audio,
    uint32_t               input_sample_rate,
    SpeechRestoreOptions   opts) {

    if (!is_loaded()) throw std::runtime_error("SpeechRestorerModel not loaded");
    SpeechRestoreResult res;
    res.sample_rate = impl_->cfg.sample_rate;
    if (audio.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> x_48k = resample_to_48k(audio, input_sample_rate, impl_->cfg.sample_rate);

    const char * env_stft_lr = std::getenv("GGML_ARIFI_LAVASR_STFT_LR");
    const bool use_stft_lr = !(env_stft_lr && std::strcmp(env_stft_lr, "0") == 0) &&
                             impl_->windows_match && opts.lr_cutoff_hz > 0.0f;
    const float inline_cutoff = use_stft_lr ? opts.lr_cutoff_hz : 0.0f;

    // Process in bounded <= 12 s overlapping chunks (0.25 s overlap crossfade) so arbitrarily long files use minimal scratch RAM!
    constexpr size_t kMaxChunk = 48000u * 12u;
    constexpr size_t kOverlap  = 48000u / 4u;
    if (x_48k.size() <= kMaxChunk) {
        res.audio_48k = impl_->run_vocos_chunk(x_48k, res.stft_ms, res.neural_ms, res.istft_ms,
                                               inline_cutoff, opts.lr_transition_bins);
    } else {
        res.audio_48k.assign(x_48k.size(), 0.0f);
        size_t pos = 0;
        while (pos < x_48k.size()) {
            const size_t end = std::min(x_48k.size(), pos + kMaxChunk);
            std::vector<float> sub(x_48k.begin() + static_cast<ptrdiff_t>(pos),
                                   x_48k.begin() + static_cast<ptrdiff_t>(end));
            auto y_sub = impl_->run_vocos_chunk(sub, res.stft_ms, res.neural_ms, res.istft_ms,
                                                inline_cutoff, opts.lr_transition_bins);
            if (pos == 0) {
                std::memcpy(res.audio_48k.data(), y_sub.data(), y_sub.size() * sizeof(float));
            } else {
                const size_t xf = std::min(kOverlap, y_sub.size());
                for (size_t i = 0; i < xf; ++i) {
                    const float a = static_cast<float>(i) / static_cast<float>(xf);
                    res.audio_48k[pos + i] = res.audio_48k[pos + i] * (1.0f - a) + y_sub[i] * a;
                }
                if (y_sub.size() > xf) {
                    std::memcpy(res.audio_48k.data() + pos + xf, y_sub.data() + xf, (y_sub.size() - xf) * sizeof(float));
                }
            }
            if (end >= x_48k.size()) break;
            pos = end - kOverlap;
        }
    }

    const auto tm0 = std::chrono::steady_clock::now();
    if (opts.lr_cutoff_hz > 0.0f && !use_stft_lr) {
        fast_lr_merge(res.audio_48k, x_48k, impl_->cfg.sample_rate, opts.lr_cutoff_hz, opts.lr_transition_bins);
    }
    if (opts.soft_limit) {
        for (float & s : res.audio_48k) {
            if (std::abs(s) > 0.85f) {
                s = 0.85f * (s >= 0.0f ? 1.0f : -1.0f) + 0.10f * std::tanh((s - 0.85f * (s >= 0.0f ? 1.0f : -1.0f)) / 0.10f);
            }
        }
    }
    const auto tm1 = std::chrono::steady_clock::now();
    res.merge_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
    res.total_ms = std::chrono::duration<double, std::milli>(tm1 - t0).count();
    const double audio_s = static_cast<double>(res.audio_48k.size()) / static_cast<double>(res.sample_rate);
    res.rtf = res.total_ms > 0.0 ? (audio_s * 1000.0 / res.total_ms) : 0.0;
    return res;
}

} // namespace llama_voice
