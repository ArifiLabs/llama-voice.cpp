#include "llama_voice/beamformer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

namespace llama_voice::dsp {

namespace {

constexpr double kPi           = 3.14159265358979323846;
constexpr double kSpeedOfSound = 343.0; // m/s at ~20 C

struct Radix2FftBf {
    int n = 0;
    std::vector<int>   bitrev;
    std::vector<float> tw_re;
    std::vector<float> tw_im;

    void init(int size) {
        n = size;
        int log2n = 0;
        for (int t = size; t > 1; t >>= 1) ++log2n;
        bitrev.resize(static_cast<size_t>(size));
        for (int i = 0; i < size; ++i) {
            int r = 0, x = i;
            for (int b = 0; b < log2n; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[static_cast<size_t>(i)] = r;
        }
        tw_re.resize(static_cast<size_t>(size / 2));
        tw_im.resize(static_cast<size_t>(size / 2));
        for (int k = 0; k < size / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(size);
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }

    void transform(float * re, float * im, bool inverse) const noexcept {
        for (int i = 0; i < n; ++i) {
            const int j = bitrev[static_cast<size_t>(i)];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len >> 1;
            const int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    const float wr = tw_re[static_cast<size_t>(j * step)];
                    const float wi = inverse ? -tw_im[static_cast<size_t>(j * step)] : tw_im[static_cast<size_t>(j * step)];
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
        if (inverse) {
            const float inv_n = 1.0f / static_cast<float>(n);
            for (int i = 0; i < n; ++i) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    void rfft(const float * x, float * out_re, float * out_im, float * tmp_re, float * tmp_im) const noexcept {
        const size_t n_u = static_cast<size_t>(n);
        for (size_t i = 0; i < n_u; ++i) {
            tmp_re[i] = x[i];
            tmp_im[i] = 0.0f;
        }
        transform(tmp_re, tmp_im, false);
        const size_t bins = n_u / 2 + 1;
        std::memcpy(out_re, tmp_re, bins * sizeof(float));
        std::memcpy(out_im, tmp_im, bins * sizeof(float));
    }

    void irfft(const float * in_re, const float * in_im, float * out_x, float * tmp_re, float * tmp_im) const noexcept {
        const size_t n_u = static_cast<size_t>(n);
        const size_t bins = n_u / 2 + 1;
        for (size_t k = 0; k < bins; ++k) {
            tmp_re[k] = in_re[k];
            tmp_im[k] = in_im[k];
        }
        for (size_t k = 1; k < n_u / 2; ++k) {
            tmp_re[n_u - k] =  in_re[k];
            tmp_im[n_u - k] = -in_im[k];
        }
        transform(tmp_re, tmp_im, true);
        std::memcpy(out_x, tmp_re, n_u * sizeof(float));
    }
};

} // namespace

struct MultiMicBeamformer::Impl {
    static constexpr int kFft  = 512;
    static constexpr int kHop  = 256; // 50% overlap-add with sqrt-Hann window (COLA exact!)
    static constexpr int kBins = kFft / 2 + 1; // 257

    BeamformerConfig cfg;
    Radix2FftBf      fft;
    std::array<float, kFft> win{}; // sqrt-Hann analysis/synthesis window

    // Precomputed steering phase shifts steer[m * kBins + k] = exp(+j * 2 * pi * f_k * tau_m)
    std::vector<float> steer_re;
    std::vector<float> steer_im;

    // Per-channel streaming staging & 512-sample overlap window [ch * kFft]
    std::vector<std::vector<float>> ch_pending;
    std::vector<float>              ch_win;
    std::array<float, kHop>         ola_tail{};

    // GSC Adaptive weights W[(M-1) * kBins + k] and smoothed per-bin noise-ref power
    std::vector<float> W_re;
    std::vector<float> W_im;
    std::array<float, kBins> P_ref{};
    std::array<float, kBins> P_ds{};

    // Reusable per-block scratch (zero heap allocations in hot path!)
    std::vector<float> aligned_re; // [M * kBins]
    std::vector<float> aligned_im; // [M * kBins]
    std::vector<float> bm_re;      // [(M-1) * kBins]
    std::vector<float> bm_im;      // [(M-1) * kBins]
    std::array<float, kFft>  tmp_re{};
    std::array<float, kFft>  tmp_im{};
    std::array<float, kFft>  td_buf{};
    std::array<float, kBins> raw_re{};
    std::array<float, kBins> raw_im{};
    std::array<float, kBins> out_re{};
    std::array<float, kBins> out_im{};

    double sum_e_in  = 0.0;
    double sum_e_out = 0.0;
    int    blocks    = 0;

    explicit Impl(BeamformerConfig c) : cfg(c) {
        cfg.channels      = std::clamp(cfg.channels, 2, 8);
        cfg.sample_rate   = std::max(8000, cfg.sample_rate);
        cfg.mic_spacing_m = std::clamp(cfg.mic_spacing_m, 0.01f, 1.0f);
        cfg.gsc_step_size = std::clamp(cfg.gsc_step_size, 0.02f, 0.75f);
        cfg.gsc_leakage   = std::clamp(cfg.gsc_leakage, 0.95f, 1.0f);

        fft.init(kFft);
        for (int i = 0; i < kFft; ++i) {
            const double h = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kFft)));
            win[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(std::max(0.0, h)));
        }

        const size_t M = static_cast<size_t>(cfg.channels);
        ch_pending.resize(M);
        ch_win.assign(M * kFft, 0.0f);
        steer_re.assign(M * kBins, 1.0f);
        steer_im.assign(M * kBins, 0.0f);
        aligned_re.assign(M * kBins, 0.0f);
        aligned_im.assign(M * kBins, 0.0f);
        bm_re.assign((M - 1) * kBins, 0.0f);
        bm_im.assign((M - 1) * kBins, 0.0f);
        W_re.assign((M - 1) * kBins, 0.0f);
        W_im.assign((M - 1) * kBins, 0.0f);

        recompute_steering();
        reset();
    }

    void recompute_steering() {
        const int M = cfg.channels;
        const double theta = static_cast<double>(cfg.target_angle_deg) * (kPi / 180.0);
        std::vector<double> tau(static_cast<size_t>(M), 0.0);
        if (cfg.circular) {
            const double R = 0.5 * static_cast<double>(cfg.mic_spacing_m);
            for (int m = 0; m < M; ++m) {
                const double phi = 2.0 * kPi * static_cast<double>(m) / static_cast<double>(M);
                tau[static_cast<size_t>(m)] = (R * std::cos(theta - phi)) / kSpeedOfSound;
            }
        } else {
            const double d = static_cast<double>(cfg.mic_spacing_m);
            const double mid = 0.5 * static_cast<double>(M - 1);
            for (int m = 0; m < M; ++m) {
                const double xm = (static_cast<double>(m) - mid) * d;
                tau[static_cast<size_t>(m)] = (xm * std::sin(theta)) / kSpeedOfSound;
            }
        }

        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < kBins; ++k) {
                const double fk = (static_cast<double>(k) * static_cast<double>(cfg.sample_rate)) / static_cast<double>(kFft);
                // Positive phase shift advances mic m by +tau_m to undo propagation delay -tau_m
                const double ang = 2.0 * kPi * fk * tau[static_cast<size_t>(m)];
                steer_re[static_cast<size_t>(m) * kBins + k] = static_cast<float>(std::cos(ang));
                steer_im[static_cast<size_t>(m) * kBins + k] = static_cast<float>(std::sin(ang));
            }
        }
    }

    void reset() {
        for (auto & v : ch_pending) v.clear();
        std::fill(ch_win.begin(), ch_win.end(), 0.0f);
        ola_tail.fill(0.0f);
        std::fill(W_re.begin(), W_re.end(), 0.0f);
        std::fill(W_im.begin(), W_im.end(), 0.0f);
        P_ref.fill(1e-4f);
        P_ds.fill(1e-4f);
        sum_e_in = sum_e_out = 0.0;
        blocks = 0;
    }

    // Process one 256-sample hop across all M channels -> 256 mono output samples.
    void process_hop(float * out_256) noexcept {
        const int M = cfg.channels;
        const int B = M - 1; // Blocking matrix channels

        // 1. Update overlap windows, FFT each channel, and phase-align to target look direction
        double e_ch0 = 0.0;
        for (int i = 0; i < kHop; ++i) {
            const float v = ch_pending[0][static_cast<size_t>(i)];
            e_ch0 += static_cast<double>(v) * static_cast<double>(v);
        }
        for (int m = 0; m < M; ++m) {
            float * cw = ch_win.data() + static_cast<size_t>(m) * kFft;
            std::memmove(cw, cw + kHop, kHop * sizeof(float));
            std::memcpy(cw + kHop, ch_pending[static_cast<size_t>(m)].data(), kHop * sizeof(float));
            for (int i = 0; i < kFft; ++i) td_buf[static_cast<size_t>(i)] = cw[i] * win[static_cast<size_t>(i)];
            fft.rfft(td_buf.data(), raw_re.data(), raw_im.data(), tmp_re.data(), tmp_im.data());

            const float * sr = steer_re.data() + static_cast<size_t>(m) * kBins;
            const float * si = steer_im.data() + static_cast<size_t>(m) * kBins;
            float * ar = aligned_re.data() + static_cast<size_t>(m) * kBins;
            float * ai = aligned_im.data() + static_cast<size_t>(m) * kBins;
            for (int k = 0; k < kBins; ++k) {
                ar[k] = raw_re[k] * sr[k] - raw_im[k] * si[k];
                ai[k] = raw_re[k] * si[k] + raw_im[k] * sr[k];
            }
        }

        // 2. Upper Branch (Steered Delay-and-Sum) + Lower Branch (Griffiths-Jim Blocking Matrix + GSC)
        const float inv_m = 1.0f / static_cast<float>(M);
        const float mu    = cfg.gsc_step_size;
        const float leak  = cfg.gsc_leakage;
        constexpr float kPowAlpha = 0.70f;
        constexpr float kReg      = 1e-7f;

        // First compute broadband blocking-matrix vs delay-and-sum ratio (frequency-independent double-talk guard!
        // At low frequencies, compact 65 mm arrays have small geometric |B| even for pure off-axis interferers,
        // so using the mid/high-band ratio avoids under-adapting low-frequency TV speech!).
        float bb_ref = 1e-8f, bb_ds = 1e-8f;
        if (cfg.enable_gsc) {
            for (int k = 16; k < kBins; ++k) {
                bb_ref += P_ref[k];
                bb_ds  += P_ds[k];
            }
        }
        const float bb_guard = std::clamp((2.5f * bb_ref) / (bb_ds + 2.5f * bb_ref + 1e-9f), 0.05f, 1.0f);

        for (int k = 0; k < kBins; ++k) {
            float ds_re = 0.0f, ds_im = 0.0f;
            for (int m = 0; m < M; ++m) {
                ds_re += aligned_re[static_cast<size_t>(m) * kBins + k];
                ds_im += aligned_im[static_cast<size_t>(m) * kBins + k];
            }
            ds_re *= inv_m;
            ds_im *= inv_m;

            if (!cfg.enable_gsc) {
                out_re[k] = ds_re;
                out_im[k] = ds_im;
                continue;
            }

            // Blocking matrix: adjacent differences cancel on-axis target identically (A_{i+1} - A_i == 0)!
            float ref_pow = 0.0f;
            float canc_re = 0.0f, canc_im = 0.0f;
            for (int i = 0; i < B; ++i) {
                const float br = aligned_re[static_cast<size_t>(i + 1) * kBins + k] - aligned_re[static_cast<size_t>(i) * kBins + k];
                const float bi = aligned_im[static_cast<size_t>(i + 1) * kBins + k] - aligned_im[static_cast<size_t>(i) * kBins + k];
                bm_re[static_cast<size_t>(i) * kBins + k] = br;
                bm_im[static_cast<size_t>(i) * kBins + k] = bi;
                ref_pow += br * br + bi * bi;

                const float wr = W_re[static_cast<size_t>(i) * kBins + k];
                const float wi = W_im[static_cast<size_t>(i) * kBins + k];
                // conj(W) * B = (wr - j*wi)*(br + j*bi)
                canc_re += wr * br + wi * bi;
                canc_im += wr * bi - wi * br;
            }

            const float yr = ds_re - canc_re;
            const float yi = ds_im - canc_im;
            out_re[k] = yr;
            out_im[k] = yi;

            const float ds_pow = ds_re * ds_re + ds_im * ds_im;
            P_ref[k] = kPowAlpha * P_ref[k] + (1.0f - kPowAlpha) * ref_pow;
            P_ds[k]  = kPowAlpha * P_ds[k]  + (1.0f - kPowAlpha) * ds_pow;

            if (ref_pow > 1e-9f) {
                const float step = (mu * bb_guard) / (P_ref[k] + kReg);
                for (int i = 0; i < B; ++i) {
                    const float br = bm_re[static_cast<size_t>(i) * kBins + k];
                    const float bi = bm_im[static_cast<size_t>(i) * kBins + k];
                    // W_new = leak * W + step * B * conj(Y)
                    float nwr = leak * W_re[static_cast<size_t>(i) * kBins + k] + step * (br * yr + bi * yi);
                    float nwi = leak * W_im[static_cast<size_t>(i) * kBins + k] + step * (bi * yr - br * yi);
                    // Norm clamp (allows deep low-frequency nulls on compact 65 mm arrays while staying stable)
                    const float mag2 = nwr * nwr + nwi * nwi;
                    if (mag2 > 225.0f) {
                        const float s = 15.0f / std::sqrt(mag2);
                        nwr *= s;
                        nwi *= s;
                    }
                    W_re[static_cast<size_t>(i) * kBins + k] = nwr;
                    W_im[static_cast<size_t>(i) * kBins + k] = nwi;
                }
            }
        }

        // 3. Inverse FFT + sqrt-Hann overlap-add synthesis
        fft.irfft(out_re.data(), out_im.data(), td_buf.data(), tmp_re.data(), tmp_im.data());
        double e_out = 0.0;
        for (int i = 0; i < kHop; ++i) {
            const float y = ola_tail[static_cast<size_t>(i)] + td_buf[static_cast<size_t>(i)] * win[static_cast<size_t>(i)];
            out_256[i] = y;
            e_out += static_cast<double>(y) * static_cast<double>(y);
            ola_tail[static_cast<size_t>(i)] = td_buf[static_cast<size_t>(kHop + i)] * win[static_cast<size_t>(kHop + i)];
        }
        sum_e_in  += e_ch0;
        sum_e_out += e_out;
        ++blocks;
    }
};

MultiMicBeamformer::MultiMicBeamformer(BeamformerConfig cfg) : impl_(std::make_unique<Impl>(cfg)) {}
MultiMicBeamformer::~MultiMicBeamformer() = default;
MultiMicBeamformer::MultiMicBeamformer(MultiMicBeamformer &&) noexcept = default;
MultiMicBeamformer & MultiMicBeamformer::operator=(MultiMicBeamformer &&) noexcept = default;

void MultiMicBeamformer::reset() {
    if (impl_) impl_->reset();
}

void MultiMicBeamformer::set_target_angle_deg(float angle_deg) {
    if (!impl_) return;
    impl_->cfg.target_angle_deg = angle_deg;
    impl_->recompute_steering();
}

const BeamformerConfig & MultiMicBeamformer::config() const noexcept {
    return impl_->cfg;
}

std::vector<float> MultiMicBeamformer::process_interleaved(std::span<const float> interleaved_f32) {
    std::vector<float> out;
    if (!impl_ || interleaved_f32.empty()) return out;
    const size_t M = static_cast<size_t>(impl_->cfg.channels);
    const size_t n_frames = interleaved_f32.size() / M;
    if (n_frames == 0) return out;

    for (size_t m = 0; m < M; ++m) {
        auto & dst = impl_->ch_pending[m];
        const size_t base = dst.size();
        dst.resize(base + n_frames);
        for (size_t i = 0; i < n_frames; ++i) {
            dst[base + i] = interleaved_f32[i * M + m];
        }
    }

    const size_t avail = impl_->ch_pending[0].size();
    const size_t n_hops = avail / static_cast<size_t>(Impl::kHop);
    out.resize(n_hops * static_cast<size_t>(Impl::kHop));
    for (size_t h = 0; h < n_hops; ++h) {
        impl_->process_hop(out.data() + h * static_cast<size_t>(Impl::kHop));
        for (size_t m = 0; m < M; ++m) {
            impl_->ch_pending[m].erase(
                impl_->ch_pending[m].begin(),
                impl_->ch_pending[m].begin() + static_cast<std::ptrdiff_t>(Impl::kHop));
        }
    }
    return out;
}

std::vector<int16_t> MultiMicBeamformer::process_interleaved_pcm16(std::span<const int16_t> interleaved_pcm16) {
    std::vector<float> f32(interleaved_pcm16.size());
    constexpr float inv = 1.0f / 32768.0f;
    for (size_t i = 0; i < interleaved_pcm16.size(); ++i) {
        f32[i] = static_cast<float>(interleaved_pcm16[i]) * inv;
    }
    auto mono_f = process_interleaved(f32);
    std::vector<int16_t> out(mono_f.size());
    for (size_t i = 0; i < mono_f.size(); ++i) {
        out[i] = static_cast<int16_t>(std::lround(std::clamp(mono_f[i] * 32767.0f, -32768.0f, 32767.0f)));
    }
    return out;
}

std::vector<float> MultiMicBeamformer::process_offline(
    std::span<const float> interleaved_f32,
    BeamformerStats *      stats_out) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!impl_ || interleaved_f32.empty()) return {};
    const size_t M = static_cast<size_t>(impl_->cfg.channels);
    const size_t n_frames = interleaved_f32.size() / M;
    if (n_frames == 0) return {};

    reset();
    // Pad by one kHop (latency compensation of 50% OLA) + tail multiple of kHop
    const size_t pad_frames = static_cast<size_t>(Impl::kHop) + ((Impl::kHop - (n_frames % Impl::kHop)) % Impl::kHop);
    std::vector<float> padded((n_frames + pad_frames) * M, 0.0f);
    std::memcpy(padded.data(), interleaved_f32.data(), n_frames * M * sizeof(float));

    auto raw_out = process_interleaved(padded);
    // Strip the kHop synthesis latency so output is sample-aligned with input!
    std::vector<float> out(n_frames, 0.0f);
    const size_t start = static_cast<size_t>(Impl::kHop);
    if (raw_out.size() > start) {
        const size_t copy_n = std::min(n_frames, raw_out.size() - start);
        std::memcpy(out.data(), raw_out.data() + start, copy_n * sizeof(float));
    }

    if (stats_out) {
        *stats_out = stats();
        stats_out->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->audio_s  = static_cast<double>(n_frames) / static_cast<double>(impl_->cfg.sample_rate);
        if (M >= 2) {
            const size_t n_est = std::min<size_t>(n_frames, 16384);
            std::vector<float> c0(n_est), c1(n_est);
            for (size_t i = 0; i < n_est; ++i) {
                c0[i] = interleaved_f32[i * M + 0];
                c1[i] = interleaved_f32[i * M + 1];
            }
            stats_out->detected_doa_deg = estimate_doa_deg(c0, c1, impl_->cfg.sample_rate, impl_->cfg.mic_spacing_m);
        }
    }
    return out;
}

float MultiMicBeamformer::estimate_doa_deg(
    std::span<const float> ch0,
    std::span<const float> ch1,
    int                    sample_rate,
    float                  mic_spacing_m) {
    const size_t n = std::min(ch0.size(), ch1.size());
    if (n < 256 || sample_rate <= 0 || mic_spacing_m <= 0.0f) return 0.0f;

    // 4x upsampled GCC-PHAT in frequency domain for sub-sample TDOA precision!
    int fft_n = 1024;
    while (static_cast<size_t>(fft_n) < n && fft_n < 16384) fft_n <<= 1;
    const int up_n = fft_n * 4;
    const int bins = fft_n / 2 + 1;
    const int up_bins = up_n / 2 + 1;

    Radix2FftBf fft, ifft;
    fft.init(fft_n);
    ifft.init(up_n);

    std::vector<float> tmp_re(static_cast<size_t>(up_n), 0.0f);
    std::vector<float> tmp_im(static_cast<size_t>(up_n), 0.0f);
    std::vector<float> buf(static_cast<size_t>(fft_n), 0.0f);
    std::vector<float> A_re(static_cast<size_t>(bins)), A_im(static_cast<size_t>(bins));
    std::vector<float> B_re(static_cast<size_t>(bins)), B_im(static_cast<size_t>(bins));

    const size_t use_n = std::min(n, static_cast<size_t>(fft_n));
    std::memcpy(buf.data(), ch0.data(), use_n * sizeof(float));
    fft.rfft(buf.data(), A_re.data(), A_im.data(), tmp_re.data(), tmp_im.data());

    std::fill(buf.begin(), buf.end(), 0.0f);
    std::memcpy(buf.data(), ch1.data(), use_n * sizeof(float));
    fft.rfft(buf.data(), B_re.data(), B_im.data(), tmp_re.data(), tmp_im.data());

    // Zero-padded PHAT cross-spectrum B * conj(A) -> peak at positive lag when ch1 lags ch0 (theta > 0)
    std::vector<float> C_re(static_cast<size_t>(up_bins), 0.0f);
    std::vector<float> C_im(static_cast<size_t>(up_bins), 0.0f);
    for (int k = 0; k < bins; ++k) {
        const float cr = B_re[k] * A_re[k] + B_im[k] * A_im[k];
        const float ci = B_im[k] * A_re[k] - B_re[k] * A_im[k];
        const float mag = std::sqrt(cr * cr + ci * ci) + 1e-6f;
        C_re[k] = cr / mag;
        C_im[k] = ci / mag;
    }
    std::vector<float> corr(static_cast<size_t>(up_n), 0.0f);
    ifft.irfft(C_re.data(), C_im.data(), corr.data(), tmp_re.data(), tmp_im.data());

    const double max_tau = static_cast<double>(mic_spacing_m) / kSpeedOfSound;
    const int max_lag = std::min(up_n / 2 - 1, static_cast<int>(std::ceil(max_tau * static_cast<double>(sample_rate) * 4.0)) + 1);
    int best_lag = 0;
    float best_v = -1e30f;
    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        const size_t idx = static_cast<size_t>((lag + up_n) % up_n);
        if (corr[idx] > best_v) {
            best_v   = corr[idx];
            best_lag = lag;
        }
    }
    const double tau_est = static_cast<double>(best_lag) / (static_cast<double>(sample_rate) * 4.0);
    const double sin_th  = std::clamp((tau_est * kSpeedOfSound) / static_cast<double>(mic_spacing_m), -1.0, 1.0);
    return static_cast<float>(std::asin(sin_th) * (180.0 / kPi));
}

BeamformerStats MultiMicBeamformer::stats() const noexcept {
    BeamformerStats st;
    if (!impl_) return st;
    st.blocks_processed = impl_->blocks;
    st.audio_s = static_cast<double>(impl_->blocks * Impl::kHop) / static_cast<double>(impl_->cfg.sample_rate);
    if (impl_->sum_e_in > 1e-12 && impl_->sum_e_out > 1e-12) {
        st.suppression_db = 10.0 * std::log10(impl_->sum_e_in / impl_->sum_e_out);
    }
    return st;
}

} // namespace llama_voice::dsp
