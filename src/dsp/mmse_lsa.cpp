#include "llama_voice/mmse_lsa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace llama_voice {
namespace dsp {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Abramowitz & Stegun (5.1.53 / 5.1.56) exact FP32 exponential integral E_1(v) = int_v^inf (e^-u / u) du.
// Max error < 2e-7 across all v > 0.
inline float expint_e1(float v) noexcept {
    if (v <= 1e-12f) v = 1e-12f;
    if (v >= 20.0f) return 0.0f;
    if (v <= 1.0f) {
        const float poly =
            (((((0.00107857f * v - 0.00976004f) * v + 0.05519968f) * v
              - 0.24991055f) * v + 0.99999193f) * v) - 0.57721566f;
        return -std::log(v) + poly;
    }
    const float num = (((v + 8.5733287401f) * v + 18.0590169730f) * v + 8.6347608925f) * v + 0.2677737343f;
    const float den = (((v + 9.5733223454f) * v + 25.6329561486f) * v + 21.0996530827f) * v + 3.9584969228f;
    return (std::exp(-v) / v) * (num / den);
}

struct Radix2Fft {
    int n = 0;
    int log2_n = 0;
    std::vector<int>   bitrev;
    std::vector<float> tw_re;
    std::vector<float> tw_im;

    void init(int n_fft) {
        n = n_fft;
        log2_n = 0;
        for (int t = n_fft; t > 1; t >>= 1) ++log2_n;
        bitrev.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            int r = 0, x = i;
            for (int b = 0; b < log2_n; ++b) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[static_cast<size_t>(i)] = r;
        }
        tw_re.resize(static_cast<size_t>(n / 2));
        tw_im.resize(static_cast<size_t>(n / 2));
        for (int k = 0; k < n / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
            tw_re[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            tw_im[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }

    void rfft(const float * in, float * out_re, float * out_im, float * scr_re, float * scr_im) const noexcept {
        for (int i = 0; i < n; ++i) {
            scr_re[i] = in[bitrev[static_cast<size_t>(i)]];
            scr_im[i] = 0.0f;
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len >> 1;
            const int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    const int tw = j * step;
                    const float wr = tw_re[static_cast<size_t>(tw)];
                    const float wi = tw_im[static_cast<size_t>(tw)];
                    const int u = i + j;
                    const int v = u + half;
                    const float tr = scr_re[v] * wr - scr_im[v] * wi;
                    const float ti = scr_re[v] * wi + scr_im[v] * wr;
                    scr_re[v] = scr_re[u] - tr;
                    scr_im[v] = scr_im[u] - ti;
                    scr_re[u] += tr;
                    scr_im[u] += ti;
                }
            }
        }
        const int n_bins = n / 2 + 1;
        std::memcpy(out_re, scr_re, static_cast<size_t>(n_bins) * sizeof(float));
        std::memcpy(out_im, scr_im, static_cast<size_t>(n_bins) * sizeof(float));
    }

    void irfft(const float * in_re, const float * in_im, float * out_t, float * scr_re, float * scr_im) const noexcept {
        const int half_n = n / 2;
        // Conjugate-symmetric Hermitian fill + bit-reverse directly
        // Using standard trick: conj(FFT(conj(X))) / N
        for (int i = 0; i < n; ++i) {
            const int src = bitrev[static_cast<size_t>(i)];
            if (src <= half_n) {
                scr_re[i] = in_re[src];
                scr_im[i] = -in_im[src]; // conjugate
            } else {
                const int m = n - src;
                scr_re[i] = in_re[m];
                scr_im[i] = in_im[m]; // conj(conj(X[m])) = +im
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len >> 1;
            const int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    const int tw = j * step;
                    const float wr = tw_re[static_cast<size_t>(tw)];
                    const float wi = tw_im[static_cast<size_t>(tw)];
                    const int u = i + j;
                    const int v = u + half;
                    const float tr = scr_re[v] * wr - scr_im[v] * wi;
                    const float ti = scr_re[v] * wi + scr_im[v] * wr;
                    scr_re[v] = scr_re[u] - tr;
                    scr_im[v] = scr_im[u] - ti;
                    scr_re[u] += tr;
                    scr_im[u] += ti;
                }
            }
        }
        const float inv_n = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            out_t[i] = scr_re[i] * inv_n;
        }
    }
};

} // namespace

struct MmseLsaDenoiser::Impl {
    MmseLsaConfig cfg;
    MmseLsaStats  st;
    Radix2Fft     fft;

    int   n_fft    = 512;
    int   hop      = 128;
    int   n_bins   = 257;
    float ola_norm = 0.5f;  // Exact WOLA normalization: sum_m w^2[n - m*hop]
    float min_gain = 0.25118864f;

    std::vector<float> win;       // Periodic sqrt-Hann [n_fft]
    std::vector<float> in_ring;   // Unprocessed input tail
    std::vector<float> ola_buf;   // [n_fft] overlap-add accumulator

    // Per-frame STFT scratch (zero heap alloc in hot loop)
    std::vector<float> frame_win;
    std::vector<float> spec_re, spec_im;
    std::vector<float> scr_re, scr_im;
    std::vector<float> frame_out;

    // Martin (2001) Minimum Statistics + Ephraim-Malah MMSE-LSA state
    std::vector<float> psd_smooth;     // [n_bins] smoothed periodogram P(t, k)
    std::vector<float> noise_psd;      // [n_bins] estimated stationary noise PSD N(t, k)
    std::vector<float> sub_mins;       // [subwin_count * n_bins] circular sub-window minima
    std::vector<float> cur_sub_min;    // [n_bins] minimum within active sub-window
    std::vector<float> prev_clean_pow; // [n_bins] |G(t-1, k) * Y(t-1, k)|^2
    std::vector<float> prev_noise_psd; // [n_bins] N(t-1, k)
    std::vector<float> xi_cur;         // [n_bins] current a priori SNR
    std::vector<float> xi_local;       // [n_bins] locally smoothed xi for OM-LSA SPP

    int    sub_idx      = 0;
    int    sub_frame    = 0;
    int    valid_subs   = 0;
    int    frame_count  = 0;
    bool   stream_init  = false;
    size_t samples_seen = 0;

    // Running telemetry accumulators
    double sup_db_sum    = 0.0;
    int    sup_db_cnt    = 0;
    double sp_gain_sum   = 0.0;
    int    sp_gain_cnt   = 0;

    explicit Impl(const MmseLsaConfig & c) : cfg(c) {
        n_fft  = (cfg.fft_size == 256 || cfg.fft_size == 512 || cfg.fft_size == 1024) ? cfg.fft_size : 512;
        hop    = std::clamp(cfg.hop_size, 32, n_fft / 2);
        n_bins = n_fft / 2 + 1;
        cfg.fft_size      = n_fft;
        cfg.hop_size      = hop;
        cfg.subwin_count  = std::clamp(cfg.subwin_count, 4, 16);
        cfg.subwin_frames = std::clamp(cfg.subwin_frames, 4, 64);
        min_gain = std::pow(10.0f, std::clamp(cfg.max_attenuation_db, -36.0f, 0.0f) / 20.0f);

        fft.init(n_fft);
        win.resize(static_cast<size_t>(n_fft));
        for (int i = 0; i < n_fft; ++i) {
            const double h = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_fft));
            win[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(std::max(0.0, h)));
        }
        // Compute exact WOLA normalization constant sum_{m} w^2[n - m*hop]
        double w2_sum = 0.0;
        for (int pos = 0; pos < n_fft; pos += hop) {
            const double w = win[static_cast<size_t>(pos)];
            w2_sum += w * w;
        }
        ola_norm = w2_sum > 1e-6 ? static_cast<float>(1.0 / w2_sum) : 0.5f;

        frame_win.resize(static_cast<size_t>(n_fft));
        spec_re.resize(static_cast<size_t>(n_bins));
        spec_im.resize(static_cast<size_t>(n_bins));
        scr_re.resize(static_cast<size_t>(n_fft));
        scr_im.resize(static_cast<size_t>(n_fft));
        frame_out.resize(static_cast<size_t>(n_fft));

        psd_smooth.resize(static_cast<size_t>(n_bins));
        noise_psd.resize(static_cast<size_t>(n_bins));
        sub_mins.resize(static_cast<size_t>(cfg.subwin_count) * static_cast<size_t>(n_bins));
        cur_sub_min.resize(static_cast<size_t>(n_bins));
        prev_clean_pow.resize(static_cast<size_t>(n_bins));
        prev_noise_psd.resize(static_cast<size_t>(n_bins));
        xi_cur.resize(static_cast<size_t>(n_bins));
        xi_local.resize(static_cast<size_t>(n_bins));

        reset();
    }

    void reset() noexcept {
        st = {};
        in_ring.clear();
        ola_buf.assign(static_cast<size_t>(n_fft), 0.0f);
        std::fill(psd_smooth.begin(), psd_smooth.end(), 0.0f);
        std::fill(noise_psd.begin(), noise_psd.end(), 0.0f);
        std::fill(sub_mins.begin(), sub_mins.end(), 1e30f);
        std::fill(cur_sub_min.begin(), cur_sub_min.end(), 1e30f);
        std::fill(prev_clean_pow.begin(), prev_clean_pow.end(), 0.0f);
        std::fill(prev_noise_psd.begin(), prev_noise_psd.end(), 1e-12f);
        std::fill(xi_cur.begin(), xi_cur.end(), 0.0f);
        std::fill(xi_local.begin(), xi_local.end(), 0.0f);
        sub_idx      = 0;
        sub_frame    = 0;
        valid_subs   = 0;
        frame_count  = 0;
        stream_init  = false;
        samples_seen = 0;
        sup_db_sum   = 0.0;
        sup_db_cnt   = 0;
        sp_gain_sum  = 0.0;
        sp_gain_cnt  = 0;
    }

    void process_one_frame(const float * seg, std::vector<float> & out_pcm) noexcept {
        for (int i = 0; i < n_fft; ++i) {
            frame_win[static_cast<size_t>(i)] = seg[i] * win[static_cast<size_t>(i)];
        }
        fft.rfft(frame_win.data(), spec_re.data(), spec_im.data(), scr_re.data(), scr_im.data());

        constexpr float kEps = 1e-12f;
        const float alpha_p  = std::clamp(cfg.alpha_psd, 0.50f, 0.96f);
        const float alpha_dd = std::clamp(cfg.alpha_dd, 0.80f, 0.99f);
        const float xi_min   = 3.162e-3f; // -25 dB

        // 1. Update smoothed periodogram & Martin (2001) Minimum Statistics noise PSD
        // Skip partial zero-padded priming frames (first n_fft/hop - 1 frames) from poisoning P_min!
        const int prime_frames = (n_fft / hop) - 1;
        const int eff_fc = std::max(0, frame_count - prime_frames);
        const float startup_frac = std::min(1.0f, static_cast<float>(eff_fc) / 24.0f);
        const float eff_bias = 1.0f + (cfg.bias_comp - 1.0f) * startup_frac;

        double total_noise_pow = 0.0;
        for (int k = 0; k < n_bins; ++k) {
            const float re = spec_re[static_cast<size_t>(k)];
            const float im = spec_im[static_cast<size_t>(k)];
            const float y2 = re * re + im * im;

            if (frame_count <= prime_frames) {
                psd_smooth[static_cast<size_t>(k)]     = y2;
                cur_sub_min[static_cast<size_t>(k)]    = y2;
                noise_psd[static_cast<size_t>(k)]      = y2;
                prev_noise_psd[static_cast<size_t>(k)] = std::max(y2, kEps);
            } else {
                const float prev_p = psd_smooth[static_cast<size_t>(k)];
                const float p_cur  = alpha_p * prev_p + (1.0f - alpha_p) * y2;
                psd_smooth[static_cast<size_t>(k)] = p_cur;

                if (p_cur < cur_sub_min[static_cast<size_t>(k)]) {
                    cur_sub_min[static_cast<size_t>(k)] = p_cur;
                }
                float p_min = cur_sub_min[static_cast<size_t>(k)];
                for (int u = 0; u < valid_subs; ++u) {
                    const float sm = sub_mins[static_cast<size_t>(u) * static_cast<size_t>(n_bins) + static_cast<size_t>(k)];
                    if (sm < p_min) p_min = sm;
                }

                const float n_raw = eff_bias * p_min;
                float n_cur = noise_psd[static_cast<size_t>(k)];
                if (n_raw < n_cur) {
                    // Track downward quickly so whispers right after silence/noise drop stay untouched
                    n_cur = 0.65f * n_cur + 0.35f * n_raw;
                } else {
                    // Track upward gently so sustained stationary fan locks in cleanly
                    // while transient speech / TV dialogue NEVER inflates N(k)!
                    const float up_rate = (eff_fc < 32) ? 0.30f : 0.12f;
                    n_cur = (1.0f - up_rate) * n_cur + up_rate * n_raw;
                }
                noise_psd[static_cast<size_t>(k)] = n_cur;
            }
            const float w_bin = (k == 0 || k == n_bins - 1) ? 1.0f : 2.0f;
            total_noise_pow += static_cast<double>(noise_psd[static_cast<size_t>(k)] * w_bin);
        }

        // Advance sub-window ring every subwin_frames (~128 ms) once past priming frames
        if (frame_count >= prime_frames) {
            ++sub_frame;
            if (sub_frame >= cfg.subwin_frames) {
                std::memcpy(sub_mins.data() + static_cast<size_t>(sub_idx) * static_cast<size_t>(n_bins),
                            cur_sub_min.data(),
                            static_cast<size_t>(n_bins) * sizeof(float));
                sub_idx = (sub_idx + 1) % cfg.subwin_count;
                if (valid_subs < cfg.subwin_count) ++valid_subs;
                std::fill(cur_sub_min.begin(), cur_sub_min.end(), 1e30f);
                sub_frame = 0;
            }
        }

        // Parseval time-domain noise RMS from windowed STFT noise power:
        // E[|Y(k)|^2] = (sum w^2) * sigma_x^2 = (N_fft / 2) * sigma_x^2 per bin (sum over N_fft bins = N_fft * (N_fft/2) * sigma_x^2)
        const double w_energy = 0.5 * static_cast<double>(n_fft);
        const double noise_var = total_noise_pow / (static_cast<double>(n_fft) * w_energy);
        const float noise_dbfs = noise_var > 1e-16
            ? static_cast<float>(10.0 * std::log10(noise_var))
            : -96.0f;
        st.est_noise_dbfs = noise_dbfs;

        // Smooth quiet-room transparency blend: below noise_gate_dbfs (-60 dBFS), G = 1.000!
        // Ramps smoothly 0 -> 1 over [noise_gate_dbfs, noise_gate_dbfs + 10 dB] (-60..-50 dBFS).
        const float engage = std::clamp((noise_dbfs - cfg.noise_gate_dbfs) * 0.10f, 0.0f, 1.0f);

        // 2. Ephraim-Malah Decision-Directed a priori SNR xi(t, k)
        float xi_frame_sum = 0.0f;
        for (int k = 0; k < n_bins; ++k) {
            const float re = spec_re[static_cast<size_t>(k)];
            const float im = spec_im[static_cast<size_t>(k)];
            const float y2 = re * re + im * im;
            const float n_cur = std::max(noise_psd[static_cast<size_t>(k)], kEps);
            const float gamma = std::min(y2 / n_cur, 1000.0f);
            const float xi_dd = alpha_dd * (prev_clean_pow[static_cast<size_t>(k)] / std::max(prev_noise_psd[static_cast<size_t>(k)], kEps))
                              + (1.0f - alpha_dd) * std::max(gamma - 1.0f, 0.0f);
            const float xi = std::max(xi_dd, xi_min);
            xi_cur[static_cast<size_t>(k)] = xi;
            xi_frame_sum += xi;
        }

        // Local 3-bin smoothed xi for Cohen (2001) OM-LSA speech presence probability
        if (cfg.enable_omlsa_spp) {
            for (int k = 0; k < n_bins; ++k) {
                const float xm = xi_cur[static_cast<size_t>(k > 0 ? k - 1 : 0)];
                const float x0 = xi_cur[static_cast<size_t>(k)];
                const float xp = xi_cur[static_cast<size_t>(k + 1 < n_bins ? k + 1 : n_bins - 1)];
                xi_local[static_cast<size_t>(k)] = 0.25f * xm + 0.50f * x0 + 0.25f * xp;
            }
        }
        const float xi_global = xi_frame_sum / static_cast<float>(n_bins);

        // 3. Ephraim-Malah MMSE-LSA closed-form gain + OM-LSA speech-presence refinement
        double frame_noise_g_sum = 0.0;
        int    frame_noise_g_cnt = 0;
        double frame_sp_g_sum    = 0.0;
        int    frame_sp_g_cnt    = 0;

        for (int k = 0; k < n_bins; ++k) {
            const float re = spec_re[static_cast<size_t>(k)];
            const float im = spec_im[static_cast<size_t>(k)];
            const float y2 = re * re + im * im;
            const float n_cur = std::max(noise_psd[static_cast<size_t>(k)], kEps);
            const float gamma = std::min(y2 / n_cur, 1000.0f);
            const float xi    = xi_cur[static_cast<size_t>(k)];

            float g = 1.0f;
            if (engage > 1e-4f) {
                const float xi_ratio = xi / (1.0f + xi);
                const float v        = xi_ratio * gamma;
                const float e1       = expint_e1(v);
                float g_lsa          = xi_ratio * std::exp(0.5f * e1);
                g_lsa = std::clamp(g_lsa, min_gain, 1.0f);

                if (cfg.enable_omlsa_spp) {
                    // Smooth speech-presence probability p in [0, 1] from local + global xi (protects weak fricatives!)
                    const float p_loc  = std::clamp((xi_local[static_cast<size_t>(k)] - 0.15f) / 1.50f, 0.0f, 1.0f);
                    const float p_glob = std::clamp((xi_global - 0.25f) / 2.00f, 0.0f, 1.0f);
                    const float p_raw  = std::max(p_loc, 0.55f * p_glob);
                    // Also check direct a posteriori SNR so sudden speech onset isn't delayed by DD smoothing
                    const float p_inst = std::clamp((gamma - 4.0f) / 6.0f, 0.0f, 1.0f);
                    const float p_sp   = std::clamp(std::max(p_raw, p_inst), 0.02f, 1.0f);
                    // Geometric OM-LSA blend: G = G_lsa^p * G_min^(1 - p)
                    g = std::pow(g_lsa, p_sp) * std::pow(min_gain, 1.0f - p_sp);
                } else {
                    g = g_lsa;
                }
                g = 1.0f - engage * (1.0f - std::clamp(g, min_gain, 1.0f));
            }

            spec_re[static_cast<size_t>(k)] = re * g;
            spec_im[static_cast<size_t>(k)] = im * g;

            prev_clean_pow[static_cast<size_t>(k)] = (g * g) * y2;
            prev_noise_psd[static_cast<size_t>(k)] = n_cur;

            if (k >= 2 && k < n_bins - 2) {
                if (gamma < 2.2f) {
                    frame_noise_g_sum += static_cast<double>(g);
                    ++frame_noise_g_cnt;
                } else if (gamma > 8.0f) {
                    frame_sp_g_sum += static_cast<double>(g);
                    ++frame_sp_g_cnt;
                }
            }
        }

        if (frame_noise_g_cnt > 0) {
            const double mg = std::max(frame_noise_g_sum / static_cast<double>(frame_noise_g_cnt), 1e-4);
            sup_db_sum += -20.0 * std::log10(mg);
            ++sup_db_cnt;
        }
        if (frame_sp_g_cnt > 0) {
            sp_gain_sum += frame_sp_g_sum / static_cast<double>(frame_sp_g_cnt);
            ++sp_gain_cnt;
        }

        // 4. Inverse RFFT + exact sqrt-Hann WOLA synthesis
        fft.irfft(spec_re.data(), spec_im.data(), frame_out.data(), scr_re.data(), scr_im.data());
        for (int i = 0; i < n_fft; ++i) {
            ola_buf[static_cast<size_t>(i)] += frame_out[static_cast<size_t>(i)] * win[static_cast<size_t>(i)] * ola_norm;
        }
        // Emit hop samples (skip initial center-pad priming hops on first frames)
        out_pcm.insert(out_pcm.end(), ola_buf.begin(), ola_buf.begin() + hop);
        std::memmove(ola_buf.data(), ola_buf.data() + hop, static_cast<size_t>(n_fft - hop) * sizeof(float));
        std::fill(ola_buf.begin() + (n_fft - hop), ola_buf.end(), 0.0f);

        ++frame_count;
    }
};

MmseLsaDenoiser::MmseLsaDenoiser(const MmseLsaConfig & cfg) : impl_(std::make_unique<Impl>(cfg)) {}
MmseLsaDenoiser::~MmseLsaDenoiser() = default;
MmseLsaDenoiser::MmseLsaDenoiser(MmseLsaDenoiser &&) noexcept = default;
MmseLsaDenoiser & MmseLsaDenoiser::operator=(MmseLsaDenoiser &&) noexcept = default;

const MmseLsaConfig & MmseLsaDenoiser::config() const noexcept {
    return impl_->cfg;
}

MmseLsaStats MmseLsaDenoiser::stats() const noexcept {
    MmseLsaStats s = impl_->st;
    s.frames_processed = impl_->frame_count;
    s.audio_s = static_cast<double>(impl_->samples_seen) / static_cast<double>(std::max(1, impl_->cfg.sample_rate));
    s.avg_suppression_db = impl_->sup_db_cnt > 0
        ? static_cast<float>(impl_->sup_db_sum / static_cast<double>(impl_->sup_db_cnt))
        : 0.0f;
    s.speech_preservation = impl_->sp_gain_cnt > 0
        ? static_cast<float>(impl_->sp_gain_sum / static_cast<double>(impl_->sp_gain_cnt))
        : 1.0f;
    return s;
}

void MmseLsaDenoiser::reset() noexcept {
    impl_->reset();
}

std::vector<float> MmseLsaDenoiser::process_f32(std::span<const float> audio) {
    if (audio.empty()) return {};
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    if (!impl_->stream_init) {
        // Prepend (n_fft - hop) zeros so sample 0 aligns exactly after priming!
        impl_->in_ring.assign(static_cast<size_t>(impl_->n_fft - impl_->hop), 0.0f);
        impl_->stream_init = true;
    }
    impl_->in_ring.insert(impl_->in_ring.end(), audio.begin(), audio.end());
    impl_->samples_seen += audio.size();

    std::vector<float> raw_out;
    const int n_fft = impl_->n_fft;
    const int hop   = impl_->hop;
    const int avail = impl_->in_ring.size() >= static_cast<size_t>(n_fft)
        ? static_cast<int>((impl_->in_ring.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1
        : 0;
    if (avail > 0) {
        raw_out.reserve(static_cast<size_t>(avail) * static_cast<size_t>(hop));
        for (int f = 0; f < avail; ++f) {
            impl_->process_one_frame(impl_->in_ring.data() + static_cast<size_t>(f) * static_cast<size_t>(hop), raw_out);
        }
        const size_t consumed = static_cast<size_t>(avail) * static_cast<size_t>(hop);
        impl_->in_ring.erase(impl_->in_ring.begin(), impl_->in_ring.begin() + static_cast<std::ptrdiff_t>(consumed));
    }

    impl_->st.process_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return raw_out;
}

std::vector<float> MmseLsaDenoiser::flush_f32() {
    if (!impl_->stream_init) return {};
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const int n_fft = impl_->n_fft;
    const int hop   = impl_->hop;
    impl_->in_ring.insert(impl_->in_ring.end(), static_cast<size_t>(n_fft), 0.0f);

    std::vector<float> out;
    const int avail = impl_->in_ring.size() >= static_cast<size_t>(n_fft)
        ? static_cast<int>((impl_->in_ring.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop)) + 1
        : 0;
    out.reserve(static_cast<size_t>(avail) * static_cast<size_t>(hop));
    for (int f = 0; f < avail; ++f) {
        impl_->process_one_frame(impl_->in_ring.data() + static_cast<size_t>(f) * static_cast<size_t>(hop), out);
    }
    impl_->in_ring.clear();
    impl_->st.process_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return out;
}

std::vector<int16_t> MmseLsaDenoiser::process_pcm16(std::span<const int16_t> pcm16) {
    if (pcm16.empty()) return {};
    std::vector<float> in_f(pcm16.size());
    constexpr float kInv = 1.0f / 32768.0f;
    for (size_t i = 0; i < pcm16.size(); ++i) in_f[i] = static_cast<float>(pcm16[i]) * kInv;
    auto out_f = process_f32(in_f);
    std::vector<int16_t> out_i16(out_f.size());
    for (size_t i = 0; i < out_f.size(); ++i) {
        out_i16[i] = static_cast<int16_t>(std::lround(std::clamp(out_f[i] * 32767.0f, -32768.0f, 32767.0f)));
    }
    return out_i16;
}

std::vector<float> MmseLsaDenoiser::process_clip_f32(std::span<const float> audio, MmseLsaStats * out_stats) {
    reset();
    if (audio.empty()) {
        if (out_stats) *out_stats = stats();
        return {};
    }
    auto main_out = process_f32(audio);
    auto tail_out = flush_f32();
    main_out.insert(main_out.end(), tail_out.begin(), tail_out.end());

    // Strip exact WOLA analysis-synthesis delay = (n_fft - hop) so output aligns sample-for-sample with input!
    const size_t delay = static_cast<size_t>(impl_->n_fft - impl_->hop);
    std::vector<float> aligned(audio.size(), 0.0f);
    for (size_t i = 0; i < audio.size(); ++i) {
        if (i + delay < main_out.size()) aligned[i] = main_out[i + delay];
    }
    if (out_stats) *out_stats = stats();
    return aligned;
}

} // namespace dsp
} // namespace llama_voice
