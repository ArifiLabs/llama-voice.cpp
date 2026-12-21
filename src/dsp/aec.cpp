#include "llama_voice/aec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>

namespace llama_voice::dsp {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Reusable power-of-2 radix-2 complex FFT (supports N = 512 for PBFDAF and larger N for GCC-PHAT).
struct Radix2Fft {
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

    // Real forward FFT: x[n] -> out_re[n/2+1], out_im[n/2+1]
    void rfft(const float * x, float * out_re, float * out_im, float * tmp_re, float * tmp_im) const noexcept {
        if (n <= 0) return;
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

    // Conjugate-symmetric inverse real FFT: in_re[n/2+1], in_im[n/2+1] -> out_x[n]
    void irfft(const float * in_re, const float * in_im, float * out_x, float * tmp_re, float * tmp_im) const noexcept {
        if (n <= 0) return;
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

// Simple linear resampler for lightweight reference tap / offline rate alignment.
std::vector<float> resample_linear(std::span<const float> in, int src_sr, int dst_sr) {
    if (in.empty() || src_sr <= 0 || dst_sr <= 0 || src_sr == dst_sr) {
        return std::vector<float>(in.begin(), in.end());
    }
    const size_t out_n = std::max<size_t>(1, static_cast<size_t>((static_cast<uint64_t>(in.size()) * static_cast<uint64_t>(dst_sr)) / static_cast<uint64_t>(src_sr)));
    std::vector<float> out(out_n);
    const double ratio = static_cast<double>(src_sr) / static_cast<double>(dst_sr);
    for (size_t i = 0; i < out_n; ++i) {
        const double pos = static_cast<double>(i) * ratio;
        const size_t i0  = std::min(in.size() - 1, static_cast<size_t>(pos));
        const size_t i1  = std::min(in.size() - 1, i0 + 1);
        const float frac = static_cast<float>(pos - static_cast<double>(i0));
        out[i] = in[i0] * (1.0f - frac) + in[i1] * frac;
    }
    return out;
}

} // namespace

struct AcousticEchoCanceller::Impl {
    static constexpr int kBlock = 256; // 16 ms @ 16 kHz (50% overlap-save with N = 512)
    static constexpr int kFft   = 512;
    static constexpr int kBins  = kFft / 2 + 1; // 257

    AecConfig cfg;
    Radix2Fft fft;
    int       n_parts = 10; // 10 * 16 ms = 160 ms tail

    // Delay compensation line on reference signal
    int                delay_samp = 0;
    std::vector<float> delay_line;
    size_t             delay_pos = 0;

    // Streaming partial-block staging
    std::vector<float> mic_pending;
    std::vector<float> ref_pending;
    std::array<float, kFft> ref_window{}; // [prev 256 | cur 256]

    // Frequency-domain reference partition ring X[p * kBins + k]
    std::vector<float> X_re;
    std::vector<float> X_im;
    int                x_head = 0;

    // Foreground & shadow adaptive weights W[p * kBins + k]
    std::vector<float> Wfg_re, Wfg_im;
    std::vector<float> Wsh_re, Wsh_im;

    // Smoothed per-bin total reference power across partitions
    std::array<float, kBins> S_xx{};

    // Smoothed block energies for two-path shadow/foreground copy & double-talk guard
    double env_d   = 1e-8;
    double env_efg = 1e-8;
    double env_esh = 1e-8;
    double env_x   = 1e-8;
    double sum_e_d   = 0.0;
    double sum_e_err = 0.0;
    int    shadow_copies    = 0;
    int    shadow_resets    = 0;
    int    blocks_processed = 0;
    double detected_delay_ms = 0.0;
    float  delay_confidence  = 0.0f;
    int    delay_updates     = 0;
    bool   delay_locked      = false;

    // Streaming online GCC-PHAT + envelope NCC bulk-delay estimator ring (only active when delay_ms == 0 && auto_delay)
    static constexpr size_t kEstBuf = 49152; // 3.072 s @ 16 kHz (~384 KB total, 0 VRAM; >85% overlap even at 450 ms BT delay)
    std::vector<float> est_mic_ring;
    std::vector<float> est_ref_ring;
    size_t             est_pos                = 0;
    size_t             est_filled             = 0;
    size_t             est_active_ref_samples = 0;
    int                blocks_since_est       = 0;
    int                low_erle_blocks        = 0;
    int                failed_delay_samp      = -1;
    bool               ever_converged_at_delay = false;
    double             recent_e_d             = 1e-8;
    double             recent_e_err           = 1e-8;
    double             recent_lin_e_err       = 1e-8;

    // Per-bin Spectral Residual Echo Suppressor (RES) state (kills nonlinear BT/speaker harmonics!)
    std::array<float, kFft>  res_err_window{};
    std::array<float, kBins> res_E_re{}, res_E_im{};
    std::array<float, kBins> res_See{}, res_Syy{}, res_Sey_re{}, res_Sey_im{};
    std::array<float, kBins> res_gain{}, res_gain_sm{};

    // Reusable scratch (zero heap allocations per block!)
    std::array<float, kFft>  tmp_re{};
    std::array<float, kFft>  tmp_im{};
    std::array<float, kFft>  td_buf{};
    std::array<float, kBins> Yfg_re{}, Yfg_im{};
    std::array<float, kBins> Ysh_re{}, Ysh_im{};
    std::array<float, kBins> Esh_re{}, Esh_im{};
    std::array<float, kBins> G_re{},   G_im{};

    explicit Impl(AecConfig c) : cfg(c) {
        fft.init(kFft);
        const int tail_samp = std::max(kBlock, (cfg.tail_ms * cfg.sample_rate + 999) / 1000);
        n_parts = std::clamp((tail_samp + kBlock - 1) / kBlock, 2, 32);
        X_re.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        X_im.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        Wfg_re.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        Wfg_im.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        Wsh_re.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        Wsh_im.assign(static_cast<size_t>(n_parts) * kBins, 0.0f);
        const int init_delay = (cfg.delay_ms > 0) ? (cfg.delay_ms * cfg.sample_rate) / 1000 : 0;
        if (cfg.delay_ms == 0 && cfg.auto_delay) {
            est_mic_ring.assign(kEstBuf, 0.0f);
            est_ref_ring.assign(kEstBuf, 0.0f);
        }
        set_delay(init_delay);
        reset();
    }

    void reset_filter_weights_only() {
        ref_window.fill(0.0f);
        std::fill(X_re.begin(), X_re.end(), 0.0f);
        std::fill(X_im.begin(), X_im.end(), 0.0f);
        std::fill(Wfg_re.begin(), Wfg_re.end(), 0.0f);
        std::fill(Wfg_im.begin(), Wfg_im.end(), 0.0f);
        std::fill(Wsh_re.begin(), Wsh_re.end(), 0.0f);
        std::fill(Wsh_im.begin(), Wsh_im.end(), 0.0f);
        x_head = 0;
        S_xx.fill(1e-4f);
        res_err_window.fill(0.0f);
        res_See.fill(1e-6f);
        res_Syy.fill(1e-6f);
        res_Sey_re.fill(0.0f);
        res_Sey_im.fill(0.0f);
        env_d = env_efg = env_esh = env_x = 1e-8;
        recent_e_d = recent_e_err = recent_lin_e_err = 1e-8;
    }

    void set_delay(int d) {
        delay_samp = std::max(0, d);
        delay_line.assign(static_cast<size_t>(std::max(1, delay_samp)), 0.0f);
        delay_pos = 0;
        detected_delay_ms = (1000.0 * static_cast<double>(delay_samp)) / static_cast<double>(std::max(1, cfg.sample_rate));
    }

    void reset() {
        std::fill(delay_line.begin(), delay_line.end(), 0.0f);
        delay_pos = 0;
        mic_pending.clear();
        ref_pending.clear();
        reset_filter_weights_only();
        sum_e_d = sum_e_err = 0.0;
        shadow_copies = shadow_resets = blocks_processed = 0;
        delay_updates = 0;
        delay_locked = (cfg.delay_ms > 0);
        delay_confidence = delay_locked ? 1.0f : 0.0f;
        if (!est_mic_ring.empty()) {
            std::fill(est_mic_ring.begin(), est_mic_ring.end(), 0.0f);
            std::fill(est_ref_ring.begin(), est_ref_ring.end(), 0.0f);
        }
        est_pos = 0;
        est_filled = 0;
        est_active_ref_samples = 0;
        blocks_since_est = 0;
        low_erle_blocks = 0;
        failed_delay_samp = -1;
        ever_converged_at_delay = false;
    }

    static bool auto_relock_enabled() {
        static const bool enabled = []() {
            const char * e = std::getenv("GGML_ARIFI_AEC_AUTO_RELOCK");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        return enabled;
    }

    // Dual-stage bulk acoustic delay estimator (product-agnostic: wired, USB, HDMI, Bluetooth A2DP, AirPlay):
    // Stage 1: DC-removed, speech-band (200..3600 Hz) overlap-normalized GCC-PHAT (sample-accurate when phase is coherent).
    // Stage 2: Phase-invariant 8 ms log-RMS envelope normalized cross-correlation (immune to BT SBC/AAC phase scrambling
    //          and room reverb smearing), with local GCC-PHAT refinement around the envelope lock.
    static int estimate_delay_internal(
        std::span<const float> mic,
        std::span<const float> ref,
        int                    max_delay_samples,
        int                    sample_rate,
        int                    exclude_center,
        int                    exclude_radius,
        float *                out_confidence) {
        if (out_confidence) *out_confidence = 0.0f;
        const size_t n_avail = std::min(mic.size(), ref.size());
        if (n_avail < 512 || max_delay_samples <= 0) return 0;

        constexpr size_t kMaxFft = 65536;
        const size_t clamped_max_d = static_cast<size_t>(std::min(max_delay_samples, 24000));
        const size_t n_use = std::min<size_t>(n_avail, kMaxFft - clamped_max_d);
        if (n_use < 512) return 0;

        int fft_n = 1024;
        while (static_cast<size_t>(fft_n) < n_use + clamped_max_d && static_cast<size_t>(fft_n) < kMaxFft) {
            fft_n <<= 1;
        }
        const int bins = fft_n / 2 + 1;
        Radix2Fft fft;
        fft.init(fft_n);

        // DC removal prevents zero-lag mains/offset bias in GCC-PHAT
        double mean_m = 0.0, mean_r = 0.0;
        for (size_t i = 0; i < n_use; ++i) {
            mean_m += mic[i];
            mean_r += ref[i];
        }
        mean_m /= static_cast<double>(n_use);
        mean_r /= static_cast<double>(n_use);

        std::vector<float> tmp_re(static_cast<size_t>(fft_n), 0.0f);
        std::vector<float> tmp_im(static_cast<size_t>(fft_n), 0.0f);
        std::vector<float> buf(static_cast<size_t>(fft_n), 0.0f);
        std::vector<float> M_re(static_cast<size_t>(bins)), M_im(static_cast<size_t>(bins));
        std::vector<float> R_re(static_cast<size_t>(bins)), R_im(static_cast<size_t>(bins));

        for (size_t i = 0; i < n_use; ++i) buf[i] = static_cast<float>(mic[i] - mean_m);
        fft.rfft(buf.data(), M_re.data(), M_im.data(), tmp_re.data(), tmp_im.data());

        std::fill(buf.begin(), buf.end(), 0.0f);
        for (size_t i = 0; i < n_use; ++i) buf[i] = static_cast<float>(ref[i] - mean_r);
        fft.rfft(buf.data(), R_re.data(), R_im.data(), tmp_re.data(), tmp_im.data());

        // Speech-band weighted GCC-PHAT (200..3600 Hz passband, smooth edges 150..200 and 3600..4200 Hz).
        // Suppresses DC/60 Hz hum and Bluetooth SBC/AAC phase-scrambled upper-band bins (>4 kHz).
        const float sr_f = static_cast<float>(std::max(8000, sample_rate));
        const float bin_hz = sr_f / static_cast<float>(fft_n);
        std::vector<float> C_re(static_cast<size_t>(bins), 0.0f), C_im(static_cast<size_t>(bins), 0.0f);
        for (int k = 1; k < bins; ++k) {
            const float hz = static_cast<float>(k) * bin_hz;
            float w = 1.0f;
            if (hz < 150.0f || hz > 4200.0f) {
                w = 0.0f;
            } else if (hz < 200.0f) {
                w = (hz - 150.0f) / 50.0f;
            } else if (hz > 3600.0f) {
                w = (4200.0f - hz) / 600.0f;
            }
            if (w <= 0.0f) continue;
            const float cr = M_re[k] * R_re[k] + M_im[k] * R_im[k];
            const float ci = M_im[k] * R_re[k] - M_re[k] * R_im[k];
            const float mag = std::sqrt(cr * cr + ci * ci) + 1e-6f;
            C_re[k] = w * (cr / mag);
            C_im[k] = w * (ci / mag);
        }
        fft.irfft(C_re.data(), C_im.data(), buf.data(), tmp_re.data(), tmp_im.data());

        const int search_max = std::min(static_cast<int>(clamped_max_d), fft_n / 2 - 1);
        auto is_excluded = [&](int lag) -> bool {
            return exclude_center >= 0 && std::abs(lag - exclude_center) <= exclude_radius;
        };

        int best_lag_phat = 0;
        float best_val_phat = -1e30f;
        double sum_sq_phat = 0.0;
        int n_phat = 0;
        for (int lag = 0; lag <= search_max; ++lag) {
            if (is_excluded(lag)) continue;
            // Compensate linearly for shorter overlap at larger lags (e.g. 250-450 ms BT delay)
            const float ov = static_cast<float>(n_use) / static_cast<float>(std::max<size_t>(256, n_use - static_cast<size_t>(lag)));
            const float v = buf[static_cast<size_t>(lag)] * ov;
            sum_sq_phat += static_cast<double>(v) * static_cast<double>(v);
            ++n_phat;
            if (v > best_val_phat) {
                best_val_phat = v;
                best_lag_phat = lag;
            }
        }
        const double rms_phat = std::sqrt(sum_sq_phat / static_cast<double>(std::max(1, n_phat)) + 1e-12);
        const float z_phat = static_cast<float>(best_val_phat / rms_phat);
        const float conf_phat = std::clamp((z_phat - 3.0f) / 10.0f, 0.0f, 1.0f);

        // Stage 2: Phase-invariant 8 ms (128-sample) log-RMS speech envelope NCC
        constexpr int kEnvHop = 128;
        const int n_frames = static_cast<int>(n_use / static_cast<size_t>(kEnvHop));
        const int max_f_lag = std::min(search_max / kEnvHop, n_frames - 40);
        int   best_f_lag = 0;
        float best_r_env = -1.0f;
        float z_env      = 0.0f;
        float conf_env   = 0.0f;
        std::vector<float> r_env_curve;

        if (max_f_lag >= 4 && n_frames >= 64) {
            std::vector<float> em(static_cast<size_t>(n_frames), 0.0f);
            std::vector<float> er(static_cast<size_t>(n_frames), 0.0f);
            for (int f = 0; f < n_frames; ++f) {
                double sm = 0.0, sr = 0.0;
                const size_t base = static_cast<size_t>(f * kEnvHop);
                for (int i = 0; i < kEnvHop; ++i) {
                    const float mv = mic[base + static_cast<size_t>(i)];
                    const float rv = ref[base + static_cast<size_t>(i)];
                    sm += static_cast<double>(mv) * static_cast<double>(mv);
                    sr += static_cast<double>(rv) * static_cast<double>(rv);
                }
                em[static_cast<size_t>(f)] = std::log(1e-4f + std::sqrt(static_cast<float>(sm / kEnvHop)));
                er[static_cast<size_t>(f)] = std::log(1e-4f + std::sqrt(static_cast<float>(sr / kEnvHop)));
            }

            r_env_curve.assign(static_cast<size_t>(max_f_lag + 1), -1.0f);
            double r_sum = 0.0, r_sum2 = 0.0;
            int r_cnt = 0;
            for (int fl = 0; fl <= max_f_lag; ++fl) {
                const int lag_s = fl * kEnvHop;
                if (is_excluded(lag_s)) continue;
                const int m_cnt = n_frames - fl;
                if (m_cnt < 40) break;
                double mm = 0.0, mr = 0.0;
                for (int f = 0; f < m_cnt; ++f) {
                    mm += em[static_cast<size_t>(f + fl)];
                    mr += er[static_cast<size_t>(f)];
                }
                mm /= static_cast<double>(m_cnt);
                mr /= static_cast<double>(m_cnt);
                double num = 0.0, dm = 0.0, dr = 0.0;
                for (int f = 0; f < m_cnt; ++f) {
                    const double am = em[static_cast<size_t>(f + fl)] - mm;
                    const double ar = er[static_cast<size_t>(f)] - mr;
                    num += am * ar;
                    dm  += am * am;
                    dr  += ar * ar;
                }
                const float r = (dm > 1e-6 && dr > 1e-6)
                    ? static_cast<float>(num / std::sqrt(dm * dr))
                    : 0.0f;
                r_env_curve[static_cast<size_t>(fl)] = r;
                r_sum  += r;
                r_sum2 += static_cast<double>(r) * static_cast<double>(r);
                ++r_cnt;
                if (r > best_r_env) {
                    best_r_env = r;
                    best_f_lag = fl;
                }
            }
            if (r_cnt > 2 && best_r_env > 0.0f) {
                // Compute background mean/std EXCLUDING the +-10-frame (+-80 ms) syllable lobe around best_f_lag
                // so natural 3-5 Hz speech syllable width never inflates std and masks a real BT echo peak!
                double bg_sum = 0.0, bg_sum2 = 0.0;
                int bg_cnt = 0;
                for (int fl = 0; fl <= max_f_lag; ++fl) {
                    if (std::abs(fl - best_f_lag) <= 10) continue;
                    const float rv = r_env_curve[static_cast<size_t>(fl)];
                    if (rv < -0.99f) continue;
                    bg_sum  += rv;
                    bg_sum2 += static_cast<double>(rv) * static_cast<double>(rv);
                    ++bg_cnt;
                }
                const double mu  = (bg_cnt > 4) ? (bg_sum / static_cast<double>(bg_cnt))
                                                : (r_sum / static_cast<double>(r_cnt));
                const double var = (bg_cnt > 4) ? std::max(1e-4, bg_sum2 / static_cast<double>(bg_cnt) - mu * mu)
                                                : std::max(1e-4, r_sum2 / static_cast<double>(r_cnt) - mu * mu);
                z_env = static_cast<float>((best_r_env - mu) / std::sqrt(var));
                if (best_r_env >= 0.42f && z_env >= 2.4f) {
                    const float zc = std::clamp((z_env - 2.0f) / 4.0f, 0.0f, 1.0f);
                    const float rc = std::clamp((best_r_env - 0.25f) / 0.55f, 0.0f, 1.0f);
                    conf_env = std::max(0.40f, zc * rc);
                }
            }
        }

        float r_at_phat = -1.0f;
        if (!r_env_curve.empty()) {
            const int pf = std::clamp(best_lag_phat / kEnvHop, 0, static_cast<int>(r_env_curve.size()) - 1);
            for (int df = -1; df <= 1; ++df) {
                const int idx = pf + df;
                if (idx >= 0 && idx < static_cast<int>(r_env_curve.size())) {
                    r_at_phat = std::max(r_at_phat, r_env_curve[static_cast<size_t>(idx)]);
                }
            }
        }

        // Prefer GCC-PHAT when it has a sharp coherent impulse that agrees with the envelope (or no strong envelope exists).
        // When BT A2DP / nonlinear distortion weakens or misleads GCC-PHAT while envelope NCC has a clear echo peak,
        // lock onto the envelope peak and refine locally with GCC-PHAT inside +-256 samples.
        const bool phat_strong = (conf_phat >= 0.45f) && (best_r_env < 0.42f || r_at_phat >= 0.65f * best_r_env);
        if (phat_strong) {
            const float c = std::max(conf_phat, conf_env);
            if (out_confidence) *out_confidence = c;
            return best_lag_phat;
        }
        if (conf_env >= 0.38f && best_r_env >= 0.42f && z_env >= 2.4f) {
            const int env_lag = best_f_lag * kEnvHop;
            const int lo = std::max(0, env_lag - 256);
            const int hi = std::min(search_max, env_lag + 256);
            int loc_best = env_lag;
            float loc_val = -1e30f;
            for (int lag = lo; lag <= hi; ++lag) {
                if (is_excluded(lag)) continue;
                const float ov = static_cast<float>(n_use) / static_cast<float>(std::max<size_t>(256, n_use - static_cast<size_t>(lag)));
                const float v = buf[static_cast<size_t>(lag)] * ov;
                if (v > loc_val) {
                    loc_val  = v;
                    loc_best = lag;
                }
            }
            const float loc_z = static_cast<float>(loc_val / rms_phat);
            const int chosen = (loc_z >= 4.0f) ? loc_best : env_lag;
            const float c = std::max(conf_env, std::clamp((loc_z - 3.0f) / 10.0f, 0.0f, 1.0f));
            if (out_confidence) *out_confidence = c;
            return chosen;
        }

        if (out_confidence) *out_confidence = conf_phat;
        return (conf_phat >= 0.20f) ? best_lag_phat : 0;
    }

    // Streaming online GCC-PHAT + envelope NCC delay tracker: locks wired / USB / HDMI / Bluetooth A2DP
    // speaker delay automatically within ~1.0 s of active far-end playback, and unlocks + re-searches
    // automatically if linear MDF ERLE fails to converge (never freezes permanently at 0 ms / ~0 dB ERLE).
    void maybe_update_online_delay(const float * mic_256, const float * ref_256) {
        if (cfg.delay_ms != 0 || !cfg.auto_delay || est_mic_ring.empty()) return;
        double e_ref_raw = 0.0;
        for (int i = 0; i < kBlock; ++i) {
            const float r = ref_256[i];
            e_ref_raw += static_cast<double>(r) * static_cast<double>(r);
            est_mic_ring[est_pos] = mic_256[i];
            est_ref_ring[est_pos] = r;
            est_pos = (est_pos + 1 == kEstBuf) ? 0 : (est_pos + 1);
        }
        est_filled = std::min(kEstBuf, est_filled + static_cast<size_t>(kBlock));
        if (e_ref_raw > 1e-5 * kBlock) {
            est_active_ref_samples += static_cast<size_t>(kBlock);
            ++blocks_since_est;
        } else {
            return;
        }

        const double recent_lin_erle_db = (recent_e_d > 1e-6 && recent_lin_e_err > 1e-12)
            ? (10.0 * std::log10(recent_e_d / recent_lin_e_err))
            : 0.0;
        const double recent_erle_db = (recent_e_d > 1e-6 && recent_e_err > 1e-12)
            ? (10.0 * std::log10(recent_e_d / recent_e_err))
            : 0.0;
        const double eval_erle_db = auto_relock_enabled() ? recent_lin_erle_db : recent_erle_db;

        // Never remain permanently delay_locked when linear echo cancellation is not actually working!
        // Distinguish never-converged broken locks (unlock fast at ~1.28 s) from previously-converged locks
        // experiencing temporary double-talk barge-in (require ~2.9 s sustained collapse before relock).
        if (auto_relock_enabled() && delay_locked) {
            if (recent_lin_erle_db >= 5.5) {
                ever_converged_at_delay = true;
                low_erle_blocks         = 0;
                failed_delay_samp       = -1;
            } else if (recent_lin_erle_db < 3.5) {
                ++low_erle_blocks;
                const int unlock_blocks = ever_converged_at_delay ? 115 : 80;
                if (low_erle_blocks >= unlock_blocks) {
                    failed_delay_samp = ever_converged_at_delay ? -1 : delay_samp;
                    delay_locked      = false;
                    low_erle_blocks   = 0;
                    blocks_since_est  = std::max(blocks_since_est, 32);
                }
            } else {
                low_erle_blocks = 0;
            }
        }

        const bool need_initial_lock = (!delay_locked && est_active_ref_samples >= 16000 && blocks_since_est >= 32);
        const bool need_relock       = (delay_locked && blocks_since_est >= 125 && eval_erle_db < 4.5 && !ever_converged_at_delay);
        if (!need_initial_lock && !need_relock) return;

        blocks_since_est = 0;
        std::vector<float> lin_mic(est_filled);
        std::vector<float> lin_ref(est_filled);
        const size_t start = (est_filled == kEstBuf) ? est_pos : 0;
        for (size_t i = 0; i < est_filled; ++i) {
            const size_t idx = (start + i) % kEstBuf;
            lin_mic[i] = est_mic_ring[idx];
            lin_ref[i] = est_ref_ring[idx];
        }
        const int max_d = (cfg.max_delay_ms * cfg.sample_rate) / 1000;
        float conf = 0.0f;
        int est = estimate_delay_internal(lin_mic, lin_ref, max_d, cfg.sample_rate, -1, 0, &conf);
        int safe_delay = std::max(0, est - kBlock);

        // If a previous delay failed to produce linear ERLE (e.g. false 0 ms lock on Bluetooth A2DP)
        // and the unconstrained estimate repeats that same failed lag without overwhelming confidence,
        // re-search excluding a +-256 sample zone around the failed delay so the true acoustic peak wins.
        if (auto_relock_enabled() && failed_delay_samp >= 0 &&
            (conf < 0.35f || (std::abs(safe_delay - failed_delay_samp) <= 192 && conf < 0.75f))) {
            float alt_conf = 0.0f;
            const int alt_est = estimate_delay_internal(
                lin_mic, lin_ref, max_d, cfg.sample_rate, failed_delay_samp + kBlock, 256, &alt_conf);
            if (alt_conf >= 0.35f) {
                est        = alt_est;
                conf       = alt_conf;
                safe_delay = std::max(0, est - kBlock);
            } else if (std::abs(safe_delay - failed_delay_samp) <= 192) {
                // Do not falsely re-assert delay_locked on the same broken lag; keep searching on next window.
                delay_confidence = conf;
                return;
            }
        }

        if (conf >= 0.35f) {
            const bool delay_changed = (delay_updates == 0) || (std::abs(safe_delay - delay_samp) > 192);
            if (delay_changed) {
                set_delay(safe_delay);
                reset_filter_weights_only();
                ever_converged_at_delay = false;
                // Pre-fill delay line from the most recent est_ref_ring samples so cancellation starts immediately!
                if (delay_samp > 0 && est_filled >= static_cast<size_t>(delay_samp)) {
                    const size_t dl_n = delay_line.size();
                    const size_t base = est_filled - static_cast<size_t>(delay_samp);
                    for (size_t i = 0; i < dl_n; ++i) {
                        delay_line[i] = lin_ref[base + i];
                    }
                    delay_pos = 0;
                }
                ++delay_updates;
            }
            delay_locked     = true;
            delay_confidence = conf;
            low_erle_blocks  = 0;
        }
    }

    // Process one exact kBlock=256 sample frame (overlap-save MDF with two-path shadow filter).
    void process_256(const float * mic_256, const float * ref_256, float * out_256) noexcept {
        // 0. Online GCC-PHAT bulk-delay tracking (no-op when delay_ms > 0 or already locked)
        maybe_update_online_delay(mic_256, ref_256);

        // 1. Shift reference overlap window [old 256 | delayed new 256]
        std::memmove(ref_window.data(), ref_window.data() + kBlock, kBlock * sizeof(float));
        double e_x_blk = 0.0;
        if (delay_samp > 0) {
            const size_t dl_n = delay_line.size();
            for (int i = 0; i < kBlock; ++i) {
                const float delayed = delay_line[delay_pos];
                delay_line[delay_pos] = ref_256[i];
                delay_pos = (delay_pos + 1 == dl_n) ? 0 : (delay_pos + 1);
                ref_window[kBlock + i] = delayed;
                e_x_blk += static_cast<double>(delayed) * static_cast<double>(delayed);
            }
        } else {
            for (int i = 0; i < kBlock; ++i) {
                const float r = ref_256[i];
                ref_window[kBlock + i] = r;
                e_x_blk += static_cast<double>(r) * static_cast<double>(r);
            }
        }

        // 2. Push new reference spectrum into circular partition ring
        x_head = (x_head == 0) ? (n_parts - 1) : (x_head - 1);
        float * X0_re = X_re.data() + static_cast<size_t>(x_head) * kBins;
        float * X0_im = X_im.data() + static_cast<size_t>(x_head) * kBins;
        fft.rfft(ref_window.data(), X0_re, X0_im, tmp_re.data(), tmp_im.data());

        // 3. Frequency-domain partitioned convolution for both foreground and shadow filters
        Yfg_re.fill(0.0f); Yfg_im.fill(0.0f);
        Ysh_re.fill(0.0f); Ysh_im.fill(0.0f);
        std::array<float, kBins> inst_pow{};
        for (int p = 0; p < n_parts; ++p) {
            const int x_idx = (x_head + p) % n_parts;
            const float * xp_re = X_re.data() + static_cast<size_t>(x_idx) * kBins;
            const float * xp_im = X_im.data() + static_cast<size_t>(x_idx) * kBins;
            const float * wf_re = Wfg_re.data() + static_cast<size_t>(p) * kBins;
            const float * wf_im = Wfg_im.data() + static_cast<size_t>(p) * kBins;
            const float * ws_re = Wsh_re.data() + static_cast<size_t>(p) * kBins;
            const float * ws_im = Wsh_im.data() + static_cast<size_t>(p) * kBins;
            for (int k = 0; k < kBins; ++k) {
                const float xr = xp_re[k], xi = xp_im[k];
                inst_pow[k] += xr * xr + xi * xi;
                Yfg_re[k] += wf_re[k] * xr - wf_im[k] * xi;
                Yfg_im[k] += wf_re[k] * xi + wf_im[k] * xr;
                Ysh_re[k] += ws_re[k] * xr - ws_im[k] * xi;
                Ysh_im[k] += ws_re[k] * xi + ws_im[k] * xr;
            }
        }

        // Smooth total per-bin reference power across partitions
        constexpr float kPowAlpha = 0.65f;
        for (int k = 0; k < kBins; ++k) {
            S_xx[k] = kPowAlpha * S_xx[k] + (1.0f - kPowAlpha) * inst_pow[k];
        }

        // 4. Inverse FFT for foreground & shadow echo estimates (overlap-save: valid output is [kBlock..kFft))
        std::array<float, kBlock> e_fg{};
        std::array<float, kBlock> e_sh{};
        fft.irfft(Yfg_re.data(), Yfg_im.data(), td_buf.data(), tmp_re.data(), tmp_im.data());
        double e_d_blk = 0.0, e_fg_blk = 0.0, e_sh_blk = 0.0;
        for (int i = 0; i < kBlock; ++i) {
            const float d = mic_256[i];
            const float ef = d - td_buf[kBlock + i];
            e_fg[i] = ef;
            e_d_blk  += static_cast<double>(d)  * static_cast<double>(d);
            e_fg_blk += static_cast<double>(ef) * static_cast<double>(ef);
        }
        fft.irfft(Ysh_re.data(), Ysh_im.data(), td_buf.data(), tmp_re.data(), tmp_im.data());
        for (int i = 0; i < kBlock; ++i) {
            const float es = mic_256[i] - td_buf[kBlock + i];
            e_sh[i] = es;
            e_sh_blk += static_cast<double>(es) * static_cast<double>(es);
        }

        // 5. Two-path shadow-to-foreground control (protects foreground filter from double-talk divergence!)
        constexpr double kEnvAlpha = 0.70;
        env_d   = kEnvAlpha * env_d   + (1.0 - kEnvAlpha) * e_d_blk;
        env_efg = kEnvAlpha * env_efg + (1.0 - kEnvAlpha) * e_fg_blk;
        env_esh = kEnvAlpha * env_esh + (1.0 - kEnvAlpha) * e_sh_blk;
        env_x   = kEnvAlpha * env_x   + (1.0 - kEnvAlpha) * e_x_blk;

        const bool ref_active = (e_x_blk > 1e-6 * kBlock);
        bool use_shadow_out = false;
        if (ref_active && env_esh < 0.92 * env_efg && env_esh < 0.96 * env_d) {
            // Shadow filter converged strictly better -> promote to foreground!
            std::memcpy(Wfg_re.data(), Wsh_re.data(), Wfg_re.size() * sizeof(float));
            std::memcpy(Wfg_im.data(), Wsh_im.data(), Wfg_im.size() * sizeof(float));
            env_efg = env_esh;
            ++shadow_copies;
            use_shadow_out = true;
        } else if (ref_active && env_esh > 1.35 * env_efg && env_efg < 0.88 * env_d) {
            // Shadow filter diverged during strong near-end double-talk -> snap back to clean foreground!
            std::memcpy(Wsh_re.data(), Wfg_re.data(), Wsh_re.size() * sizeof(float));
            std::memcpy(Wsh_im.data(), Wfg_im.data(), Wsh_im.size() * sizeof(float));
            env_esh = env_efg;
            ++shadow_resets;
        }

        // Output safeguard: never emit an amplified error if filter hasn't locked yet
        const float * chosen = use_shadow_out ? e_sh.data() : e_fg.data();
        const double chosen_e = use_shadow_out ? e_sh_blk : e_fg_blk;
        double lin_e = chosen_e;
        double final_e = chosen_e;
        if (chosen_e <= e_d_blk * 1.05 || !ref_active) {
            std::memcpy(out_256, chosen, kBlock * sizeof(float));
        } else {
            std::memcpy(out_256, mic_256, kBlock * sizeof(float));
            lin_e   = e_d_blk;
            final_e = e_d_blk;
        }

        // Per-bin coherence + Wiener Residual Echo Suppressor (RES) for nonlinear Bluetooth / speaker distortion.
        // Operates on the 257 overlap-save FFT bins (<0.05 ms/block) and preserves near-end double-talk cleanly!
        if (cfg.post_filter) {
            std::memmove(res_err_window.data(), res_err_window.data() + kBlock, kBlock * sizeof(float));
            std::memcpy(res_err_window.data() + kBlock, out_256, kBlock * sizeof(float));
            if (ref_active && e_d_blk > 1e-8) {
                fft.rfft(res_err_window.data(), res_E_re.data(), res_E_im.data(), tmp_re.data(), tmp_im.data());
                const float * y_re = use_shadow_out ? Ysh_re.data() : Yfg_re.data();
                const float * y_im = use_shadow_out ? Ysh_im.data() : Yfg_im.data();
                constexpr float kResAlpha = 0.72f;
                constexpr float kNlBeta   = 0.12f; // Nonlinear harmonic/BT codec residual floor
                constexpr float kOverSub  = 1.25f;
                constexpr float kMinGain  = 0.10f; // -20 dB ceiling avoids musical-noise zeroing
                for (int k = 0; k < kBins; ++k) {
                    const float er = res_E_re[k], ei = res_E_im[k];
                    const float yr = y_re[k],     yi = y_im[k];
                    const float pee = er * er + ei * ei;
                    const float pyy = yr * yr + yi * yi;
                    const float cre = er * yr + ei * yi;
                    const float cim = ei * yr - er * yi;
                    res_See[k]    = kResAlpha * res_See[k]    + (1.0f - kResAlpha) * pee;
                    res_Syy[k]    = kResAlpha * res_Syy[k]    + (1.0f - kResAlpha) * pyy;
                    res_Sey_re[k] = kResAlpha * res_Sey_re[k] + (1.0f - kResAlpha) * cre;
                    res_Sey_im[k] = kResAlpha * res_Sey_im[k] + (1.0f - kResAlpha) * cim;

                    const float coh_num = res_Sey_re[k] * res_Sey_re[k] + res_Sey_im[k] * res_Sey_im[k];
                    const float coh     = coh_num / (res_See[k] * res_Syy[k] + 1e-10f);
                    const float p_res   = std::max(std::clamp(coh, 0.0f, 1.0f) * res_See[k], kNlBeta * res_Syy[k]);
                    const float g       = (res_See[k] - kOverSub * p_res) / (res_See[k] + 1e-8f);
                    res_gain[k]         = std::clamp(g, kMinGain, 1.0f);
                }
                // 3-bin spectral smoothing prevents musical noise artifacts
                res_gain_sm[0] = 0.75f * res_gain[0] + 0.25f * res_gain[1];
                for (int k = 1; k + 1 < kBins; ++k) {
                    res_gain_sm[k] = 0.20f * res_gain[k - 1] + 0.60f * res_gain[k] + 0.20f * res_gain[k + 1];
                }
                res_gain_sm[kBins - 1] = 0.25f * res_gain[kBins - 2] + 0.75f * res_gain[kBins - 1];
                for (int k = 0; k < kBins; ++k) {
                    res_E_re[k] *= res_gain_sm[k];
                    res_E_im[k] *= res_gain_sm[k];
                }
                fft.irfft(res_E_re.data(), res_E_im.data(), td_buf.data(), tmp_re.data(), tmp_im.data());
                final_e = 0.0;
                for (int i = 0; i < kBlock; ++i) {
                    const float v = td_buf[kBlock + i];
                    out_256[i] = v;
                    final_e += static_cast<double>(v) * static_cast<double>(v);
                }
            }
        }

        if (ref_active) {
            sum_e_d          += e_d_blk;
            sum_e_err        += final_e;
            recent_e_d        = 0.96 * recent_e_d       + 0.04 * e_d_blk;
            recent_e_err      = 0.96 * recent_e_err     + 0.04 * final_e;
            recent_lin_e_err  = 0.96 * recent_lin_e_err + 0.04 * lin_e;
        }

        // 6. Constrained PBFDAF update on shadow filter (when reference energy is active)
        if (ref_active) {
            // Zero-pad error [0..255] = 0, [256..511] = e_sh -> E_sh = RFFT
            std::memset(td_buf.data(), 0, kBlock * sizeof(float));
            std::memcpy(td_buf.data() + kBlock, e_sh.data(), kBlock * sizeof(float));
            fft.rfft(td_buf.data(), Esh_re.data(), Esh_im.data(), tmp_re.data(), tmp_im.data());

            // Adaptive step-size damped slightly during high near-end / double-talk residual
            const float mu_base = std::clamp(cfg.step_size, 0.05f, 0.85f);
            const float leak    = std::clamp(cfg.leakage, 0.99f, 1.0f);
            const float reg     = 1e-3f * static_cast<float>(kFft);
            for (int p = 0; p < n_parts; ++p) {
                const int x_idx = (x_head + p) % n_parts;
                const float * xp_re = X_re.data() + static_cast<size_t>(x_idx) * kBins;
                const float * xp_im = X_im.data() + static_cast<size_t>(x_idx) * kBins;
                for (int k = 0; k < kBins; ++k) {
                    const float inv_s = mu_base / (S_xx[k] + reg);
                    // conj(X) * E_sh
                    G_re[k] = (xp_re[k] * Esh_re[k] + xp_im[k] * Esh_im[k]) * inv_s;
                    G_im[k] = (xp_re[k] * Esh_im[k] - xp_im[k] * Esh_re[k]) * inv_s;
                }
                // Gradient constraint: IRFFT -> keep first kBlock samples, zero second kBlock -> RFFT
                fft.irfft(G_re.data(), G_im.data(), td_buf.data(), tmp_re.data(), tmp_im.data());
                std::memset(td_buf.data() + kBlock, 0, kBlock * sizeof(float));
                fft.rfft(td_buf.data(), G_re.data(), G_im.data(), tmp_re.data(), tmp_im.data());

                float * ws_re = Wsh_re.data() + static_cast<size_t>(p) * kBins;
                float * ws_im = Wsh_im.data() + static_cast<size_t>(p) * kBins;
                for (int k = 0; k < kBins; ++k) {
                    ws_re[k] = ws_re[k] * leak + G_re[k];
                    ws_im[k] = ws_im[k] * leak + G_im[k];
                }
            }
        }
        ++blocks_processed;
    }
};

AcousticEchoCanceller::AcousticEchoCanceller(AecConfig cfg) : impl_(std::make_unique<Impl>(cfg)) {}
AcousticEchoCanceller::~AcousticEchoCanceller() = default;
AcousticEchoCanceller::AcousticEchoCanceller(AcousticEchoCanceller &&) noexcept = default;
AcousticEchoCanceller & AcousticEchoCanceller::operator=(AcousticEchoCanceller &&) noexcept = default;

void AcousticEchoCanceller::reset() {
    if (impl_) impl_->reset();
}

void AcousticEchoCanceller::set_delay_samples(int delay_samples) {
    if (impl_) impl_->set_delay(delay_samples);
}

int AcousticEchoCanceller::delay_samples() const noexcept {
    return impl_ ? impl_->delay_samp : 0;
}

const AecConfig & AcousticEchoCanceller::config() const noexcept {
    return impl_->cfg;
}

AecStats AcousticEchoCanceller::stats() const noexcept {
    AecStats st;
    if (!impl_) return st;
    st.detected_delay_ms = impl_->detected_delay_ms;
    st.delay_confidence  = impl_->delay_confidence;
    st.delay_updates     = impl_->delay_updates;
    st.delay_locked      = impl_->delay_locked;
    st.shadow_copies     = impl_->shadow_copies;
    st.shadow_resets     = impl_->shadow_resets;
    st.blocks_processed  = impl_->blocks_processed;
    st.audio_s           = static_cast<double>(impl_->blocks_processed * Impl::kBlock) / static_cast<double>(std::max(1, impl_->cfg.sample_rate));
    if (impl_->sum_e_d > 1e-12 && impl_->sum_e_err > 1e-12) {
        st.erle_db = 10.0 * std::log10(impl_->sum_e_d / impl_->sum_e_err);
    }
    if (impl_->recent_e_d > 1e-9 && impl_->recent_e_err > 1e-12) {
        st.erle_recent_db = 10.0 * std::log10(impl_->recent_e_d / impl_->recent_e_err);
    }
    return st;
}

std::vector<float> AcousticEchoCanceller::process(std::span<const float> mic, std::span<const float> ref) {
    const size_t n = std::min(mic.size(), ref.size());
    std::vector<float> out;
    if (!impl_ || n == 0) return out;
    out.reserve(n);

    impl_->mic_pending.insert(impl_->mic_pending.end(), mic.begin(), mic.begin() + static_cast<std::ptrdiff_t>(n));
    impl_->ref_pending.insert(impl_->ref_pending.end(), ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(n));

    size_t pos = 0;
    std::array<float, Impl::kBlock> blk_out{};
    while (pos + Impl::kBlock <= impl_->mic_pending.size()) {
        impl_->process_256(impl_->mic_pending.data() + pos, impl_->ref_pending.data() + pos, blk_out.data());
        out.insert(out.end(), blk_out.begin(), blk_out.end());
        pos += Impl::kBlock;
    }
    if (pos > 0) {
        impl_->mic_pending.erase(impl_->mic_pending.begin(), impl_->mic_pending.begin() + static_cast<std::ptrdiff_t>(pos));
        impl_->ref_pending.erase(impl_->ref_pending.begin(), impl_->ref_pending.begin() + static_cast<std::ptrdiff_t>(pos));
    }
    return out;
}

std::vector<int16_t> AcousticEchoCanceller::process_pcm16(std::span<const int16_t> mic, std::span<const int16_t> ref) {
    const size_t n = std::min(mic.size(), ref.size());
    std::vector<float> mf(n), rf(n);
    constexpr float inv = 1.0f / 32768.0f;
    for (size_t i = 0; i < n; ++i) {
        mf[i] = static_cast<float>(mic[i]) * inv;
        rf[i] = static_cast<float>(ref[i]) * inv;
    }
    auto of = process(mf, rf);
    std::vector<int16_t> out(of.size());
    for (size_t i = 0; i < of.size(); ++i) {
        out[i] = static_cast<int16_t>(std::lround(std::clamp(of[i] * 32767.0f, -32768.0f, 32767.0f)));
    }
    return out;
}

int AcousticEchoCanceller::estimate_delay_samples(
    std::span<const float> mic,
    std::span<const float> ref,
    int                    max_delay_samples,
    float *                out_confidence) {
    return Impl::estimate_delay_internal(mic, ref, max_delay_samples, 16000, -1, 0, out_confidence);
}

std::vector<float> AcousticEchoCanceller::cancel_offline(
    std::span<const float> mic,
    std::span<const float> ref,
    int                    sample_rate,
    AecStats *             stats_out) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n_in = std::min(mic.size(), ref.size());
    if (!impl_ || n_in == 0) return {};

    std::vector<float> m16 = (sample_rate == impl_->cfg.sample_rate)
        ? std::vector<float>(mic.begin(), mic.begin() + static_cast<std::ptrdiff_t>(n_in))
        : resample_linear(mic.first(n_in), sample_rate, impl_->cfg.sample_rate);
    std::vector<float> r16 = (sample_rate == impl_->cfg.sample_rate)
        ? std::vector<float>(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(n_in))
        : resample_linear(ref.first(n_in), sample_rate, impl_->cfg.sample_rate);
    const size_t n16 = std::min(m16.size(), r16.size());
    m16.resize(n16);
    r16.resize(n16);

    reset();
    if (impl_->cfg.delay_ms == 0 && impl_->cfg.auto_delay) {
        const int max_d = (impl_->cfg.max_delay_ms * impl_->cfg.sample_rate) / 1000;
        float conf = 0.0f;
        const int est = estimate_delay_samples(m16, r16, max_d, &conf);
        // Back off by 16 ms (256 samples) so early room reflections stay safely inside causal partition 0!
        const int safe_delay = std::max(0, est - Impl::kBlock);
        impl_->set_delay(safe_delay);
        impl_->delay_confidence = conf;
        impl_->delay_locked     = true;
        impl_->delay_updates    = 1;
    }

    // Pad tail to multiple of kBlock so exact sample length is preserved!
    const size_t pad = (Impl::kBlock - (n16 % Impl::kBlock)) % Impl::kBlock;
    if (pad > 0) {
        m16.resize(n16 + pad, 0.0f);
        r16.resize(n16 + pad, 0.0f);
    }
    auto out16 = process(m16, r16);
    out16.resize(n16);

    std::vector<float> out = (sample_rate == impl_->cfg.sample_rate)
        ? std::move(out16)
        : resample_linear(out16, impl_->cfg.sample_rate, sample_rate);
    if (out.size() > n_in) out.resize(n_in);

    if (stats_out) {
        *stats_out = stats();
        stats_out->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_out->audio_s  = static_cast<double>(n_in) / static_cast<double>(std::max(1, sample_rate));
    }
    return out;
}

// ============================================================================
// PlaybackRefRing (Multi-Consumer Broadcast Reference Ring)
// ============================================================================

PlaybackRefRing::PlaybackRefRing(size_t capacity_samples)
    : ring_(std::max<size_t>(16000, capacity_samples), 0.0f) {}

void PlaybackRefRing::push_audio(std::span<const float> audio, uint32_t sample_rate, int64_t now_ms) {
    if (audio.empty() || sample_rate == 0) return;
    std::vector<float> resamp;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        resamp = resample_linear(audio, static_cast<int>(sample_rate), 16000);
        src = resamp;
    }
    std::lock_guard<std::mutex> lk(mu_);
    // Track the real-time acoustic playback horizon: TTS engines synthesize at 5x-90x RT,
    // pushing a 6-second reply in < 0.8s while the speaker continues playing for the full 6s.
    const int64_t prev_end_ms = std::max(last_push_ms_, playback_end_ms_);
    const bool new_burst = (last_push_ms_ == 0) || (now_ms >= prev_end_ms + 3000);
    if (new_burst) {
        burst_start_sample_ = total_written_;
        burst_start_ms_     = now_ms;
        legacy_cursor_      = total_written_;
    }
    const size_t cap = ring_.size();
    for (float v : src) {
        ring_[static_cast<size_t>(total_written_ % cap)] = v;
        ++total_written_;
    }
    const int64_t dur_ms = static_cast<int64_t>((src.size() * 1000ULL + 8000ULL) / 16000ULL);
    const int64_t cap_ms = static_cast<int64_t>((cap * 1000ULL) / 16000ULL);
    const int64_t base_ms = (playback_end_ms_ > now_ms) ? playback_end_ms_ : now_ms;
    playback_end_ms_ = std::min(base_ms + dur_ms, now_ms + cap_ms);
    last_push_ms_ = now_ms;
}

void PlaybackRefRing::push_live_reference(std::span<const float> audio, uint32_t sample_rate, int64_t now_ms) {
    if (audio.empty() || sample_rate == 0) return;
    std::vector<float> resamp;
    std::span<const float> src = audio;
    if (sample_rate != 16000) {
        resamp = resample_linear(audio, static_cast<int>(sample_rate), 16000);
        src = resamp;
    }
    double sum2 = 0.0;
    for (float v : src) sum2 += static_cast<double>(v) * static_cast<double>(v);
    const float rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(std::max<size_t>(1, src.size()))));
    const float rms_db = 20.0f * std::log10(std::max(rms, 1e-6f));

    std::lock_guard<std::mutex> lk(mu_);
    const size_t cap = ring_.size();
    for (float v : src) {
        ring_[static_cast<size_t>(total_written_ % cap)] = v;
        ++total_written_;
    }
    live_connected_     = true;
    live_last_rx_ms_    = now_ms;
    live_rms_db_        = rms_db;
    total_live_samples_ += src.size();
    // Only consider host playback active when monitor carries actual audio above digital silence (-72 dBFS).
    if (rms >= 2.5e-4f) {
        live_active_ms_ = now_ms;
    }
}

void PlaybackRefRing::push_live_reference_pcm16(std::span<const int16_t> pcm, uint32_t sample_rate, int64_t now_ms) {
    if (pcm.empty() || sample_rate == 0) return;
    std::vector<float> f32(pcm.size());
    for (size_t i = 0; i < pcm.size(); ++i) {
        f32[i] = static_cast<float>(pcm[i]) / 32768.0f;
    }
    push_live_reference(f32, sample_rate, now_ms);
}

void PlaybackRefRing::mark_live_disconnected() {
    std::lock_guard<std::mutex> lk(mu_);
    live_connected_ = false;
    live_rms_db_    = -120.0f;
}

void PlaybackRefRing::read_reference(uint64_t & cursor, size_t n_samples, int64_t now_ms, std::vector<float> & out_ref) const {
    out_ref.assign(n_samples, 0.0f);
    if (n_samples == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t cap = static_cast<uint64_t>(ring_.size());
    const uint64_t earliest = (total_written_ > cap) ? (total_written_ - cap) : 0;

    // Live continuous loopback mode: tight drift-proof read anchored near the real-time write head.
    // Prevents USB-mic vs Bluetooth-speaker quartz clock skew from accumulating lag over 24/7 uptime.
    if (live_connected_ && live_last_rx_ms_ > 0 && now_ms <= live_last_rx_ms_ + 2500) {
        constexpr uint64_t kTargetLag = 512;   // 32 ms jitter buffer ahead of wired/BT/HDMI acoustic delay
        constexpr uint64_t kMaxLag    = 24000; // 1.5 s burst tolerance (absorbs STT/TCP bursts without snapping delay lock)
        const uint64_t snap_pos = (total_written_ > kTargetLag)
            ? std::max(earliest, total_written_ - kTargetLag)
            : earliest;
        const bool live_silent_idle = (live_active_ms_ == 0 || now_ms > live_active_ms_ + 1500);
        if (cursor == kCursorAuto || cursor < earliest || cursor > total_written_ ||
            (total_written_ - cursor) > kMaxLag ||
            (live_silent_idle && (total_written_ - cursor) > 2 * kTargetLag)) {
            cursor = snap_pos;
        }
        if (cursor >= total_written_) {
            return;
        }
        const uint64_t avail = total_written_ - cursor;
        const size_t take = static_cast<size_t>(std::min<uint64_t>(n_samples, avail));
        for (size_t i = 0; i < take; ++i) {
            out_ref[i] = ring_[static_cast<size_t>((cursor + i) % cap)];
        }
        cursor += take;
        return;
    }

    // Discard stale TTS burst reference audio only after the real-time playback horizon ended > 3 seconds ago.
    const int64_t end_ms = std::max(last_push_ms_, playback_end_ms_);
    if (last_push_ms_ == 0 || now_ms >= end_ms + 3000) {
        cursor = total_written_;
        return;
    }
    const uint64_t min_valid = std::max(earliest, burst_start_sample_);
    if (cursor == kCursorAuto) {
        // Late-joining consumer (e.g. mid-reply STT barge-in): align to current wall-clock playback offset!
        const int64_t elapsed_ms = std::max<int64_t>(0, now_ms - burst_start_ms_);
        const uint64_t approx = burst_start_sample_ + static_cast<uint64_t>(elapsed_ms) * 16ULL;
        cursor = std::clamp(approx, min_valid, total_written_);
    } else if (cursor < min_valid) {
        // Idle consumer waking up for a new utterance burst: snap cleanly to sample 0 of the new burst!
        cursor = min_valid;
    }
    if (cursor >= total_written_) {
        return;
    }
    const uint64_t avail = total_written_ - cursor;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(n_samples, avail));
    for (size_t i = 0; i < take; ++i) {
        out_ref[i] = ring_[static_cast<size_t>((cursor + i) % cap)];
    }
    cursor += take;
}

void PlaybackRefRing::pop_reference(size_t n_samples, int64_t now_ms, std::vector<float> & out_ref) {
    uint64_t cur = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur = legacy_cursor_;
    }
    read_reference(cur, n_samples, now_ms, out_ref);
    {
        std::lock_guard<std::mutex> lk(mu_);
        legacy_cursor_ = cur;
    }
}

bool PlaybackRefRing::is_playing(int64_t now_ms, int64_t hold_ms) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (live_connected_ && live_last_rx_ms_ > 0 && now_ms <= live_last_rx_ms_ + 2500) {
        return (live_active_ms_ > 0 && now_ms <= live_active_ms_ + hold_ms);
    }
    const int64_t end_ms = std::max(last_push_ms_, playback_end_ms_);
    return (last_push_ms_ > 0 && now_ms <= end_ms + hold_ms);
}

bool PlaybackRefRing::is_live_connected(int64_t now_ms, int64_t timeout_ms) const {
    std::lock_guard<std::mutex> lk(mu_);
    return live_connected_ && live_last_rx_ms_ > 0 && now_ms <= live_last_rx_ms_ + timeout_ms;
}

bool PlaybackRefRing::is_live_active(int64_t now_ms, int64_t hold_ms) const {
    std::lock_guard<std::mutex> lk(mu_);
    return live_connected_ && live_active_ms_ > 0 && now_ms <= live_active_ms_ + hold_ms;
}

float PlaybackRefRing::live_rms_db() const {
    std::lock_guard<std::mutex> lk(mu_);
    return live_rms_db_;
}

uint64_t PlaybackRefRing::total_live_samples() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_live_samples_;
}

int64_t PlaybackRefRing::playback_end_ms() const {
    std::lock_guard<std::mutex> lk(mu_);
    return std::max(last_push_ms_, playback_end_ms_);
}

void PlaybackRefRing::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    std::fill(ring_.begin(), ring_.end(), 0.0f);
    burst_start_sample_ = total_written_;
    burst_start_ms_     = 0;
    legacy_cursor_      = total_written_;
    last_push_ms_       = 0;
    playback_end_ms_    = 0;
    live_connected_     = false;
    live_last_rx_ms_    = 0;
    live_active_ms_     = 0;
    live_rms_db_        = -120.0f;
}

} // namespace llama_voice::dsp
