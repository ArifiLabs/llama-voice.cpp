#include "llama_voice/beamformer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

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

void compute_array_delays(
    int                  M,
    float                mic_spacing_m,
    bool                 circular,
    float                angle_deg,
    std::vector<double> & tau_out) {
    tau_out.resize(static_cast<size_t>(M));
    const double theta = static_cast<double>(angle_deg) * (kPi / 180.0);
    if (circular) {
        const double R = 0.5 * static_cast<double>(mic_spacing_m);
        for (int m = 0; m < M; ++m) {
            const double phi = 2.0 * kPi * static_cast<double>(m) / static_cast<double>(M);
            tau_out[static_cast<size_t>(m)] = (R * std::cos(theta - phi)) / kSpeedOfSound;
        }
    } else {
        const double d   = static_cast<double>(mic_spacing_m);
        const double mid = 0.5 * static_cast<double>(M - 1);
        for (int m = 0; m < M; ++m) {
            const double xm = (static_cast<double>(m) - mid) * d;
            tau_out[static_cast<size_t>(m)] = (xm * std::sin(theta)) / kSpeedOfSound;
        }
    }
}

// Evaluate broadband SRP-PHAT across all M*(M-1)/2 pairs on pre-normalized cross-spectra
// `phat_re/im[pair * n_band + b]` covering bins [k_min .. k_max] of an FFT of size `fft_n`.
float solve_srp_phat_deg(
    const float * phat_re,
    const float * phat_im,
    int           M,
    int           sample_rate,
    float         mic_spacing_m,
    bool          circular,
    int           fft_n,
    int           k_min,
    int           k_max,
    int           valid_pair_bins,
    float *       confidence_out) {
    const int n_band = k_max - k_min + 1;
    if (M < 2 || n_band <= 0 || valid_pair_bins <= 0) {
        if (confidence_out) *confidence_out = 0.0f;
        return 0.0f;
    }
    const double df = static_cast<double>(sample_rate) / static_cast<double>(fft_n);
    std::vector<double> tau(static_cast<size_t>(M), 0.0);

    auto score_angle = [&](float deg) -> double {
        compute_array_delays(M, mic_spacing_m, circular, deg, tau);
        double acc = 0.0;
        int pair = 0;
        for (int a = 0; a < M; ++a) {
            for (int b = a + 1; b < M; ++b, ++pair) {
                const double dtau = tau[static_cast<size_t>(b)] - tau[static_cast<size_t>(a)];
                const double step = 2.0 * kPi * df * dtau;
                const double phi0 = step * static_cast<double>(k_min);
                double c  = std::cos(phi0);
                double s  = std::sin(phi0);
                const double dc = std::cos(step);
                const double ds = std::sin(step);
                const float * pr = phat_re + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                const float * pi = phat_im + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                for (int i = 0; i < n_band; ++i) {
                    acc += static_cast<double>(pr[i]) * c - static_cast<double>(pi[i]) * s;
                    const double nc = c * dc - s * ds;
                    const double ns = s * dc + c * ds;
                    c = nc;
                    s = ns;
                }
            }
        }
        return acc;
    };

    float best_deg = 0.0f;
    double best_score = -1e30;
    if (circular) {
        for (int deg = 0; deg < 360; deg += 5) {
            const double sc = score_angle(static_cast<float>(deg));
            if (sc > best_score) {
                best_score = sc;
                best_deg   = static_cast<float>(deg);
            }
        }
        const float coarse = best_deg;
        for (int d = -5; d <= 5; ++d) {
            const float cand = MultiMicBeamformer::normalize_angle_360(coarse + static_cast<float>(d));
            const double sc  = score_angle(cand);
            if (sc > best_score) {
                best_score = sc;
                best_deg   = cand;
            }
        }
        // Parabolic sub-degree refinement around peak
        const double ym = score_angle(MultiMicBeamformer::normalize_angle_360(best_deg - 1.0f));
        const double y0 = best_score;
        const double yp = score_angle(MultiMicBeamformer::normalize_angle_360(best_deg + 1.0f));
        const double denom = (ym - 2.0 * y0 + yp);
        if (std::fabs(denom) > 1e-9) {
            const double delta = std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
            best_deg = MultiMicBeamformer::normalize_angle_360(best_deg + static_cast<float>(delta));
        }
    } else {
        for (int deg = -90; deg <= 90; deg += 4) {
            const double sc = score_angle(static_cast<float>(deg));
            if (sc > best_score) {
                best_score = sc;
                best_deg   = static_cast<float>(deg);
            }
        }
        const float coarse = best_deg;
        for (int step_i = -8; step_i <= 8; ++step_i) {
            const float cand = std::clamp(coarse + 0.5f * static_cast<float>(step_i), -90.0f, 90.0f);
            const double sc  = score_angle(cand);
            if (sc > best_score) {
                best_score = sc;
                best_deg   = cand;
            }
        }
    }

    if (confidence_out) {
        *confidence_out = static_cast<float>(
            std::clamp(best_score / static_cast<double>(valid_pair_bins), -1.0, 1.0));
    }
    return best_deg;
}

} // namespace

struct MultiMicBeamformer::Impl {
    static constexpr int kFft           = 512;
    static constexpr int kHop           = 256; // 50% overlap-add with sqrt-Hann window (COLA exact!)
    static constexpr int kBins          = kFft / 2 + 1; // 257
    static constexpr int kDoaAccumHops  = 4;   // 64 ms @ 16 kHz per streaming DOA update

    BeamformerConfig cfg;
    Radix2FftBf      fft;
    std::array<float, kFft> win{}; // sqrt-Hann analysis/synthesis window

    // Precomputed steering phase shifts steer[m * kBins + k] = exp(+j * 2 * pi * f_k * tau_m)
    std::vector<float> steer_re;
    std::vector<float> steer_im;

    // Precomputed upper-branch quiescent weights wq[m * kBins + k] (1/M uniform, or LCMV fixed-null weights)
    // Applied as ds = sum_m conj(wq[m,k]) * aligned[m,k], preserving wq^H * 1 == 1.0 identically!
    std::vector<float> wq_re;
    std::vector<float> wq_im;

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
    std::vector<float> raw_all_re; // [M * kBins]
    std::vector<float> raw_all_im; // [M * kBins]
    std::vector<float> aligned_re; // [M * kBins]
    std::vector<float> aligned_im; // [M * kBins]
    std::vector<float> bm_re;      // [(M-1) * kBins]
    std::vector<float> bm_im;      // [(M-1) * kBins]
    std::array<float, kFft>  tmp_re{};
    std::array<float, kFft>  tmp_im{};
    std::array<float, kFft>  td_buf{};
    std::array<float, kBins> out_re{};
    std::array<float, kBins> out_im{};

    // Streaming SRP-PHAT DOA + auto-steer state
    int                doa_k_min      = 10;
    int                doa_k_max      = 128;
    int                doa_n_pairs    = 1;
    int                doa_accum_hops = 0;
    std::vector<float> xspec_re;      // [n_pairs * n_band]
    std::vector<float> xspec_im;      // [n_pairs * n_band]
    std::vector<float> phat_re;       // [n_pairs * n_band]
    std::vector<float> phat_im;       // [n_pairs * n_band]
    float              active_steer_deg = 0.0f;
    float              steered_deg      = 0.0f;
    bool               steer_locked     = false;
    double             last_doa_deg     = 0.0;
    bool               doa_valid        = false;
    bool               doa_in_ignored_cone = false;

    double sum_e_in  = 0.0;
    double sum_e_out = 0.0;
    int    blocks    = 0;

    explicit Impl(BeamformerConfig c) : cfg(c) {
        cfg.channels           = std::clamp(cfg.channels, 2, 8);
        cfg.sample_rate        = std::max(8000, cfg.sample_rate);
        cfg.mic_spacing_m      = std::clamp(cfg.mic_spacing_m, 0.01f, 1.0f);
        cfg.gsc_step_size      = std::clamp(cfg.gsc_step_size, 0.02f, 0.75f);
        cfg.gsc_leakage        = std::clamp(cfg.gsc_leakage, 0.95f, 1.0f);
        cfg.auto_steer_alpha   = std::clamp(cfg.auto_steer_alpha, 0.05f, 1.0f);
        cfg.auto_steer_min_rms = std::max(1e-4f, cfg.auto_steer_min_rms);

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
        wq_re.assign(M * kBins, 1.0f / static_cast<float>(M));
        wq_im.assign(M * kBins, 0.0f);
        raw_all_re.assign(M * kBins, 0.0f);
        raw_all_im.assign(M * kBins, 0.0f);
        aligned_re.assign(M * kBins, 0.0f);
        aligned_im.assign(M * kBins, 0.0f);
        bm_re.assign((M - 1) * kBins, 0.0f);
        bm_im.assign((M - 1) * kBins, 0.0f);
        W_re.assign((M - 1) * kBins, 0.0f);
        W_im.assign((M - 1) * kBins, 0.0f);

        const double df = static_cast<double>(cfg.sample_rate) / static_cast<double>(kFft);
        doa_k_min = std::clamp(static_cast<int>(std::ceil(300.0 / df)), 1, kBins - 2);
        doa_k_max = std::clamp(static_cast<int>(std::floor(std::min(4000.0, 0.45 * cfg.sample_rate) / df)), doa_k_min + 1, kBins - 1);
        doa_n_pairs = (cfg.channels * (cfg.channels - 1)) / 2;
        const size_t n_band = static_cast<size_t>(doa_k_max - doa_k_min + 1);
        xspec_re.assign(static_cast<size_t>(doa_n_pairs) * n_band, 0.0f);
        xspec_im.assign(static_cast<size_t>(doa_n_pairs) * n_band, 0.0f);
        phat_re.assign(static_cast<size_t>(doa_n_pairs) * n_band, 0.0f);
        phat_im.assign(static_cast<size_t>(doa_n_pairs) * n_band, 0.0f);

        reset();
    }

    void recompute_steering() {
        const int M = cfg.channels;
        std::vector<double> tau;
        compute_array_delays(M, cfg.mic_spacing_m, cfg.circular, steered_deg, tau);

        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < kBins; ++k) {
                const double fk = (static_cast<double>(k) * static_cast<double>(cfg.sample_rate)) / static_cast<double>(kFft);
                // Positive phase shift advances mic m by +tau_m to undo propagation delay -tau_m
                const double ang = 2.0 * kPi * fk * tau[static_cast<size_t>(m)];
                steer_re[static_cast<size_t>(m) * kBins + k] = static_cast<float>(std::cos(ang));
                steer_im[static_cast<size_t>(m) * kBins + k] = static_cast<float>(std::sin(ang));
            }
        }

        const float inv_m = 1.0f / static_cast<float>(M);
        std::fill(wq_re.begin(), wq_re.end(), inv_m);
        std::fill(wq_im.begin(), wq_im.end(), 0.0f);

        if (cfg.has_null_angle) {
            // Closed-form WNG-bounded LCMV quiescent weights:
            // Preserves target (wq^H * 1 == 1.0) identically while placing an immediate deep null
            // toward cfg.null_angle_deg from block #0 without blowing up low-frequency mic noise.
            std::vector<double> tau_null;
            compute_array_delays(M, cfg.mic_spacing_m, cfg.circular, cfg.null_angle_deg, tau_null);
            std::vector<double> an_re(static_cast<size_t>(M));
            std::vector<double> an_im(static_cast<size_t>(M));
            constexpr double kMaxBeta = 0.999;
            constexpr double kMaxWng  = 225.0; // Matches GSC 15x norm cap so compact 65 mm arrays achieve deep low-band nulls safely
            for (int k = 1; k < kBins; ++k) {
                const double fk = (static_cast<double>(k) * static_cast<double>(cfg.sample_rate)) / static_cast<double>(kFft);
                double rho_re = 0.0, rho_im = 0.0;
                for (int m = 0; m < M; ++m) {
                    const double dtau = tau_null[static_cast<size_t>(m)] - tau[static_cast<size_t>(m)];
                    const double ang  = -2.0 * kPi * fk * dtau;
                    const double ar   = std::cos(ang);
                    const double ai   = std::sin(ang);
                    an_re[static_cast<size_t>(m)] = ar;
                    an_im[static_cast<size_t>(m)] = ai;
                    // rho = (1/M) * sum_m conj(a_n[m])
                    rho_re += ar;
                    rho_im -= ai;
                }
                rho_re /= static_cast<double>(M);
                rho_im /= static_cast<double>(M);
                const double r2 = rho_re * rho_re + rho_im * rho_im;
                if (r2 < 1e-8) continue; // Already orthogonal to null angle!

                double beta = kMaxBeta;
                auto wng_at = [&](double b) -> double {
                    const double d = 1.0 - b * r2;
                    return ((1.0 - r2) + r2 * (1.0 - b) * (1.0 - b)) / (d * d + 1e-18);
                };
                if (wng_at(beta) > kMaxWng) {
                    double lo = 0.0, hi = kMaxBeta;
                    for (int it = 0; it < 14; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        if (wng_at(mid) <= kMaxWng) lo = mid;
                        else hi = mid;
                    }
                    beta = lo;
                }
                const double denom = static_cast<double>(M) * (1.0 - beta * r2);
                if (denom <= 1e-9) continue;
                for (int m = 0; m < M; ++m) {
                    // w[m] = (1 - beta * rho * a_n[m]) / denom
                    const double pr = rho_re * an_re[static_cast<size_t>(m)] - rho_im * an_im[static_cast<size_t>(m)];
                    const double pi = rho_re * an_im[static_cast<size_t>(m)] + rho_im * an_re[static_cast<size_t>(m)];
                    wq_re[static_cast<size_t>(m) * kBins + k] = static_cast<float>((1.0 - beta * pr) / denom);
                    wq_im[static_cast<size_t>(m) * kBins + k] = static_cast<float>((-beta * pi) / denom);
                }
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
        std::fill(xspec_re.begin(), xspec_re.end(), 0.0f);
        std::fill(xspec_im.begin(), xspec_im.end(), 0.0f);
        doa_accum_hops      = 0;
        active_steer_deg    = cfg.circular ? MultiMicBeamformer::normalize_angle_360(cfg.target_angle_deg)
                                           : std::clamp(cfg.target_angle_deg, -90.0f, 90.0f);
        steered_deg         = active_steer_deg;
        steer_locked        = false;
        last_doa_deg        = active_steer_deg;
        doa_valid           = false;
        doa_in_ignored_cone = false;
        sum_e_in = sum_e_out = 0.0;
        blocks = 0;
        recompute_steering();
    }

    // Update streaming SRP-PHAT DOA from raw_all_re/im and auto-steer when enabled.
    void update_streaming_doa(double e_ch0) noexcept {
        const float rms = static_cast<float>(std::sqrt(e_ch0 / static_cast<double>(kHop)));
        if (rms < cfg.auto_steer_min_rms) return;

        const int M = cfg.channels;
        const int n_band = doa_k_max - doa_k_min + 1;
        int pair = 0;
        for (int a = 0; a < M; ++a) {
            const float * ar = raw_all_re.data() + static_cast<size_t>(a) * kBins;
            const float * ai = raw_all_im.data() + static_cast<size_t>(a) * kBins;
            for (int b = a + 1; b < M; ++b, ++pair) {
                const float * br = raw_all_re.data() + static_cast<size_t>(b) * kBins;
                const float * bi = raw_all_im.data() + static_cast<size_t>(b) * kBins;
                float * xr = xspec_re.data() + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                float * xi = xspec_im.data() + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                for (int i = 0; i < n_band; ++i) {
                    const int k = doa_k_min + i;
                    // X_b * conj(X_a)
                    xr[i] += br[k] * ar[k] + bi[k] * ai[k];
                    xi[i] += bi[k] * ar[k] - br[k] * ai[k];
                }
            }
        }
        ++doa_accum_hops;
        if (doa_accum_hops < kDoaAccumHops) return;

        const size_t total = static_cast<size_t>(doa_n_pairs) * static_cast<size_t>(n_band);
        int valid = 0;
        for (size_t idx = 0; idx < total; ++idx) {
            const float re = xspec_re[idx];
            const float im = xspec_im[idx];
            const float mag = std::sqrt(re * re + im * im);
            if (mag > 1e-12f) {
                phat_re[idx] = re / mag;
                phat_im[idx] = im / mag;
                ++valid;
            } else {
                phat_re[idx] = 0.0f;
                phat_im[idx] = 0.0f;
            }
            xspec_re[idx] = 0.0f;
            xspec_im[idx] = 0.0f;
        }
        doa_accum_hops = 0;
        if (valid <= 0) return;

        float conf = 0.0f;
        const float est = solve_srp_phat_deg(
            phat_re.data(), phat_im.data(), M, cfg.sample_rate, cfg.mic_spacing_m,
            cfg.circular, kFft, doa_k_min, doa_k_max, valid, &conf);
        if (conf < 0.20f) return;

        last_doa_deg        = static_cast<double>(est);
        doa_valid           = true;
        doa_in_ignored_cone = cfg.has_ignore_cone &&
                              MultiMicBeamformer::angle_in_cone_deg(est, cfg.ignore_min_deg, cfg.ignore_max_deg);

        if (!cfg.auto_steer) return;
        // Never auto-steer onto an ignored TV/noise cone or onto the fixed null direction!
        if (doa_in_ignored_cone) return;
        if (cfg.has_null_angle && std::fabs(MultiMicBeamformer::shortest_angle_diff_deg(est, cfg.null_angle_deg)) < 18.0f) {
            return;
        }

        if (!steer_locked) {
            active_steer_deg = est;
            steer_locked     = true;
        } else {
            const float delta = cfg.circular
                ? MultiMicBeamformer::shortest_angle_diff_deg(active_steer_deg, est)
                : (est - active_steer_deg);
            active_steer_deg = cfg.circular
                ? MultiMicBeamformer::normalize_angle_360(active_steer_deg + cfg.auto_steer_alpha * delta)
                : std::clamp(active_steer_deg + cfg.auto_steer_alpha * delta, -90.0f, 90.0f);
        }

        const float shift = cfg.circular
            ? std::fabs(MultiMicBeamformer::shortest_angle_diff_deg(steered_deg, active_steer_deg))
            : std::fabs(active_steer_deg - steered_deg);
        if (shift >= 2.5f) {
            steered_deg = active_steer_deg;
            recompute_steering();
            if (shift >= 15.0f) {
                // Large look-direction jump changes the blocking-matrix basis: reset GSC weights cleanly
                std::fill(W_re.begin(), W_re.end(), 0.0f);
                std::fill(W_im.begin(), W_im.end(), 0.0f);
                P_ref.fill(1e-4f);
                P_ds.fill(1e-4f);
            } else {
                // Small tracking adjustment: gently damp GSC weights to follow smoothly
                for (float & w : W_re) w *= 0.80f;
                for (float & w : W_im) w *= 0.80f;
            }
        }
    }

    // Process one 256-sample hop across all M channels -> 256 mono output samples.
    void process_hop(float * out_256) noexcept {
        const int M = cfg.channels;
        const int B = M - 1; // Blocking matrix channels

        // 1. Update overlap windows and FFT each channel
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
            float * rr = raw_all_re.data() + static_cast<size_t>(m) * kBins;
            float * ri = raw_all_im.data() + static_cast<size_t>(m) * kBins;
            fft.rfft(td_buf.data(), rr, ri, tmp_re.data(), tmp_im.data());
        }

        // 1b. Update broadband M-mic DOA (and auto-steer steering vector before phase alignment)
        update_streaming_doa(e_ch0);

        for (int m = 0; m < M; ++m) {
            const float * rr = raw_all_re.data() + static_cast<size_t>(m) * kBins;
            const float * ri = raw_all_im.data() + static_cast<size_t>(m) * kBins;
            const float * sr = steer_re.data() + static_cast<size_t>(m) * kBins;
            const float * si = steer_im.data() + static_cast<size_t>(m) * kBins;
            float * ar = aligned_re.data() + static_cast<size_t>(m) * kBins;
            float * ai = aligned_im.data() + static_cast<size_t>(m) * kBins;
            for (int k = 0; k < kBins; ++k) {
                ar[k] = rr[k] * sr[k] - ri[k] * si[k];
                ai[k] = rr[k] * si[k] + ri[k] * sr[k];
            }
        }

        // 2. Upper Branch (Steered Delay-and-Sum / LCMV Fixed-Null) + Lower Branch (Blocking Matrix + GSC)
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
                const size_t idx = static_cast<size_t>(m) * kBins + static_cast<size_t>(k);
                const float ar = aligned_re[idx];
                const float ai = aligned_im[idx];
                const float wr = wq_re[idx];
                const float wi = wq_im[idx];
                // conj(wq) * aligned
                ds_re += wr * ar + wi * ai;
                ds_im += wr * ai - wi * ar;
            }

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
    impl_->active_steer_deg = impl_->cfg.circular ? normalize_angle_360(angle_deg)
                                                  : std::clamp(angle_deg, -90.0f, 90.0f);
    impl_->steered_deg      = impl_->active_steer_deg;
    impl_->steer_locked     = true;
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
            float conf = 0.0f;
            const float doa = estimate_doa_multimic_deg(
                interleaved_f32, static_cast<int>(M), impl_->cfg.sample_rate,
                impl_->cfg.mic_spacing_m, impl_->cfg.circular, &conf);
            stats_out->detected_doa_deg = static_cast<double>(doa);
            stats_out->doa_valid        = (conf >= 0.15f);
            stats_out->doa_in_ignored_cone = impl_->cfg.has_ignore_cone && stats_out->doa_valid &&
                                             angle_in_cone_deg(doa, impl_->cfg.ignore_min_deg, impl_->cfg.ignore_max_deg);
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

float MultiMicBeamformer::estimate_doa_multimic_deg(
    std::span<const float> interleaved_f32,
    int                    channels,
    int                    sample_rate,
    float                  mic_spacing_m,
    bool                   circular,
    float *                confidence_out) {
    if (confidence_out) *confidence_out = 0.0f;
    if (channels < 2 || channels > 8 || sample_rate < 8000 || mic_spacing_m <= 0.0f) return 0.0f;
    const size_t M = static_cast<size_t>(channels);
    const size_t n_frames = interleaved_f32.size() / M;
    if (n_frames < 128) return 0.0f;

    constexpr int kFft  = 512;
    constexpr int kHop  = 256;
    constexpr int kBins = kFft / 2 + 1;
    Radix2FftBf fft;
    fft.init(kFft);

    std::array<float, kFft> win{};
    for (int i = 0; i < kFft; ++i) {
        win[static_cast<size_t>(i)] = static_cast<float>(
            0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kFft))));
    }

    const double df = static_cast<double>(sample_rate) / static_cast<double>(kFft);
    const int k_min = std::clamp(static_cast<int>(std::ceil(300.0 / df)), 1, kBins - 2);
    const int k_max = std::clamp(static_cast<int>(std::floor(std::min(4000.0, 0.45 * sample_rate) / df)), k_min + 1, kBins - 1);
    const int n_band  = k_max - k_min + 1;
    const int n_pairs = (channels * (channels - 1)) / 2;

    // Scan frame RMS first so silence does not dilute broadband cross-spectra
    const size_t max_frames_scan = std::min<size_t>(n_frames, static_cast<size_t>(sample_rate) * 4u);
    const size_t n_hops = (max_frames_scan >= static_cast<size_t>(kFft))
        ? (1u + (max_frames_scan - static_cast<size_t>(kFft)) / static_cast<size_t>(kHop))
        : 1u;
    std::vector<float> hop_rms(n_hops, 0.0f);
    float peak_rms = 0.0f;
    for (size_t h = 0; h < n_hops; ++h) {
        const size_t start = h * static_cast<size_t>(kHop);
        const size_t avail = std::min<size_t>(kFft, n_frames - start);
        double e = 0.0;
        for (size_t i = 0; i < avail; ++i) {
            const float v = interleaved_f32[(start + i) * M];
            e += static_cast<double>(v) * static_cast<double>(v);
        }
        hop_rms[h] = static_cast<float>(std::sqrt(e / static_cast<double>(std::max<size_t>(1, avail))));
        peak_rms = std::max(peak_rms, hop_rms[h]);
    }
    if (peak_rms < 1e-5f) return 0.0f;
    const float rms_gate = 0.25f * peak_rms;

    std::vector<float> xspec_re(static_cast<size_t>(n_pairs) * static_cast<size_t>(n_band), 0.0f);
    std::vector<float> xspec_im(static_cast<size_t>(n_pairs) * static_cast<size_t>(n_band), 0.0f);
    std::vector<float> ch_re(M * static_cast<size_t>(kBins), 0.0f);
    std::vector<float> ch_im(M * static_cast<size_t>(kBins), 0.0f);
    std::array<float, kFft> td{}, tre{}, tim{};

    for (size_t h = 0; h < n_hops; ++h) {
        if (hop_rms[h] < rms_gate) continue;
        const size_t start = h * static_cast<size_t>(kHop);
        const size_t avail = std::min<size_t>(kFft, n_frames - start);
        for (size_t m = 0; m < M; ++m) {
            td.fill(0.0f);
            for (size_t i = 0; i < avail; ++i) {
                td[i] = interleaved_f32[(start + i) * M + m] * win[i];
            }
            fft.rfft(td.data(), ch_re.data() + m * kBins, ch_im.data() + m * kBins, tre.data(), tim.data());
        }
        int pair = 0;
        for (size_t a = 0; a < M; ++a) {
            const float * ar = ch_re.data() + a * kBins;
            const float * ai = ch_im.data() + a * kBins;
            for (size_t b = a + 1; b < M; ++b, ++pair) {
                const float * br = ch_re.data() + b * kBins;
                const float * bi = ch_im.data() + b * kBins;
                float * xr = xspec_re.data() + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                float * xi = xspec_im.data() + static_cast<size_t>(pair) * static_cast<size_t>(n_band);
                for (int i = 0; i < n_band; ++i) {
                    const int k = k_min + i;
                    xr[i] += br[k] * ar[k] + bi[k] * ai[k];
                    xi[i] += bi[k] * ar[k] - br[k] * ai[k];
                }
            }
        }
    }

    int valid = 0;
    for (size_t idx = 0; idx < xspec_re.size(); ++idx) {
        const float mag = std::sqrt(xspec_re[idx] * xspec_re[idx] + xspec_im[idx] * xspec_im[idx]);
        if (mag > 1e-12f) {
            xspec_re[idx] /= mag;
            xspec_im[idx] /= mag;
            ++valid;
        } else {
            xspec_re[idx] = 0.0f;
            xspec_im[idx] = 0.0f;
        }
    }
    return solve_srp_phat_deg(
        xspec_re.data(), xspec_im.data(), channels, sample_rate, mic_spacing_m,
        circular, kFft, k_min, k_max, valid, confidence_out);
}

float MultiMicBeamformer::normalize_angle_360(float deg) noexcept {
    if (!std::isfinite(deg)) return 0.0f;
    float a = std::fmod(deg, 360.0f);
    if (a < 0.0f) a += 360.0f;
    if (a >= 360.0f) a = 0.0f;
    return a;
}

float MultiMicBeamformer::shortest_angle_diff_deg(float from_deg, float to_deg) noexcept {
    float d = normalize_angle_360(to_deg - from_deg);
    if (d > 180.0f) d -= 360.0f;
    return d;
}

bool MultiMicBeamformer::angle_in_cone_deg(float angle_deg, float min_deg, float max_deg) noexcept {
    if (!std::isfinite(angle_deg) || !std::isfinite(min_deg) || !std::isfinite(max_deg)) return false;
    const float a  = normalize_angle_360(angle_deg);
    const float lo = normalize_angle_360(min_deg);
    const float hi = normalize_angle_360(max_deg);
    if (lo <= hi) {
        return (a >= lo && a <= hi);
    }
    // Wrap-around arc across 0/360 deg (e.g. 345:15 or -15:15)
    return (a >= lo || a <= hi);
}

bool MultiMicBeamformer::parse_doa_range(std::string_view spec, float & min_deg, float & max_deg) noexcept {
    const size_t sep = spec.find_first_of(":,");
    if (sep == std::string_view::npos || sep == 0 || sep + 1 >= spec.size()) return false;
    std::string a_s(spec.substr(0, sep));
    std::string b_s(spec.substr(sep + 1));
    char * end_a = nullptr;
    char * end_b = nullptr;
    const float lo = std::strtof(a_s.c_str(), &end_a);
    const float hi = std::strtof(b_s.c_str(), &end_b);
    if (!end_a || end_a == a_s.c_str() || !end_b || end_b == b_s.c_str()) return false;
    while (*end_a == ' ' || *end_a == '\t') ++end_a;
    while (*end_b == ' ' || *end_b == '\t') ++end_b;
    if (*end_a != '\0' || *end_b != '\0') return false;
    if (!std::isfinite(lo) || !std::isfinite(hi)) return false;
    min_deg = lo;
    max_deg = hi;
    return true;
}

BeamformerStats MultiMicBeamformer::stats() const noexcept {
    BeamformerStats st;
    if (!impl_) return st;
    st.blocks_processed    = impl_->blocks;
    st.audio_s             = static_cast<double>(impl_->blocks * Impl::kHop) / static_cast<double>(impl_->cfg.sample_rate);
    st.detected_doa_deg    = impl_->last_doa_deg;
    st.active_steer_deg    = static_cast<double>(impl_->steered_deg);
    st.doa_valid           = impl_->doa_valid;
    st.doa_in_ignored_cone = impl_->doa_in_ignored_cone;
    if (impl_->sum_e_in > 1e-12 && impl_->sum_e_out > 1e-12) {
        st.suppression_db = 10.0 * std::log10(impl_->sum_e_in / impl_->sum_e_out);
    }
    return st;
}

} // namespace llama_voice::dsp
