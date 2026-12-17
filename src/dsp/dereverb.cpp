#include "llama_voice/dereverb.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>

namespace llama_voice::dsp {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct ComplexF {
    float re = 0.0f;
    float im = 0.0f;
};

inline ComplexF c_add(ComplexF a, ComplexF b) noexcept { return {a.re + b.re, a.im + b.im}; }
inline ComplexF c_sub(ComplexF a, ComplexF b) noexcept { return {a.re - b.re, a.im - b.im}; }
inline ComplexF c_mul(ComplexF a, ComplexF b) noexcept { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
inline ComplexF c_mul_conj(ComplexF a, ComplexF b) noexcept { return {a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im}; }
inline ComplexF c_conj_mul(ComplexF a, ComplexF b) noexcept { return {a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re}; }
inline ComplexF c_scale(ComplexF a, float s) noexcept { return {a.re * s, a.im * s}; }
inline float    c_mag2(ComplexF a) noexcept { return a.re * a.re + a.im * a.im; }

void fft_radix2(std::vector<ComplexF> & a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = (inverse ? 2.0f : -2.0f) * kPi / static_cast<float>(len);
        const ComplexF wlen{std::cos(ang), std::sin(ang)};
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            ComplexF w{1.0f, 0.0f};
            for (size_t j = 0; j < half; ++j) {
                const ComplexF u = a[i + j];
                const ComplexF v = c_mul(a[i + j + half], w);
                a[i + j]        = c_add(u, v);
                a[i + j + half] = c_sub(u, v);
                w               = c_mul(w, wlen);
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (auto & x : a) {
            x.re *= inv_n;
            x.im *= inv_n;
        }
    }
}

} // namespace

struct OnlineDereverberator::Impl {
    DereverbConfig cfg;
    int            n_fft    = 512;
    int            hop      = 128;
    int            n_bins   = 257;
    int            delay    = 3;
    int            taps     = 10;
    int            hist_len = 13; // delay + taps
    float          alpha    = 0.990f;
    float          inv_alpha = 1.0f / 0.990f;
    float          strength = 0.85f;
    float          late_beta = 0.45f;
    float          late_decay = 0.85f;
    float          min_gain = 0.20f;

    // Analysis/synthesis sqrt-Hann window normalized for 75% WOLA perfect reconstruction
    std::vector<float> window;
    float              ola_norm = 1.0f;

    // Streaming STFT overlap buffers
    std::vector<float> in_fifo;
    std::vector<float> out_ola;
    std::vector<ComplexF> fft_buf;

    // Per-bin STFT history ring buffer: hist[slot * n_bins + f]
    std::vector<ComplexF> spec_hist;
    int                   hist_head   = 0;
    int                   frames_seen = 0;

    // Per-bin Online RLS-WPE state:
    //   g[f * taps + k]              : K-tap complex linear predictor
    //   P[(f * taps + r) * taps + c] : K x K Hermitian inverse correlation matrix
    std::vector<ComplexF> wpe_g;
    std::vector<ComplexF> wpe_p;
    std::vector<float>    var_ema;       // Smoothed target speech variance lambda_f(t)
    std::vector<float>    late_psd;      // Causal Lebart late-reverb envelope R_late(t, f)
    std::vector<float>    cur_psd_ema;   // Fast smoothed current bin PSD (removes Rayleigh jitter)
    std::vector<float>    spec_pow_cur;  // Scratch buffer [n_bins]

    // Scratch per-bin RLS vectors (size taps)
    std::vector<ComplexF> y_tilde;
    std::vector<ComplexF> u_vec;
    std::vector<ComplexF> k_vec;

    // Live telemetry
    double sum_in_pow       = 0.0;
    double sum_out_pow      = 0.0;
    double sum_tail_in_pow  = 0.0;
    double sum_tail_out_pow = 0.0;
    double sum_gain_db      = 0.0;
    int    frames_done  = 0;
    double total_ms     = 0.0;
    size_t total_in_smp = 0;

    explicit Impl(DereverbConfig c) : cfg(c) {
        // Sanitize config
        if (cfg.sample_rate < 8000) cfg.sample_rate = 16000;
        int fsz = 256;
        while (fsz < cfg.fft_size && fsz < 2048) fsz <<= 1;
        cfg.fft_size = fsz;
        cfg.hop_size = std::clamp(cfg.hop_size, cfg.fft_size / 8, cfg.fft_size / 2);
        // Ensure hop divides fft_size cleanly for exact COLA
        if (cfg.fft_size % cfg.hop_size != 0) cfg.hop_size = cfg.fft_size / 4;
        cfg.prediction_delay  = std::clamp(cfg.prediction_delay, 1, 12);
        cfg.filter_taps       = std::clamp(cfg.filter_taps, 2, 20);
        cfg.forgetting_factor = std::clamp(cfg.forgetting_factor, 0.94f, 0.999f);
        cfg.strength          = std::clamp(cfg.strength, 0.0f, 1.0f);
        cfg.late_suppress     = std::clamp(cfg.late_suppress, 0.0f, 0.85f);
        cfg.estimated_rt60_s  = std::clamp(cfg.estimated_rt60_s, 0.15f, 2.0f);
        cfg.min_gain_db       = std::clamp(cfg.min_gain_db, -24.0f, -1.0f);

        n_fft      = cfg.fft_size;
        hop        = cfg.hop_size;
        n_bins     = n_fft / 2 + 1;
        delay      = cfg.prediction_delay;
        taps       = cfg.filter_taps;
        hist_len   = delay + taps;
        alpha      = cfg.forgetting_factor;
        inv_alpha  = 1.0f / alpha;
        strength   = cfg.strength;
        late_beta  = cfg.late_suppress;
        min_gain   = std::pow(10.0f, cfg.min_gain_db / 20.0f);

        // Lebart exponential energy decay per STFT hop (slight +25% envelope margin tracks decaying room tails smoothly)
        const float hop_s = static_cast<float>(hop) / static_cast<float>(cfg.sample_rate);
        late_decay = std::exp(-13.81551056f * hop_s / (cfg.estimated_rt60_s * 1.35f));

        // Periodic sqrt-Hann window for exact WOLA unity reconstruction
        window.resize(static_cast<size_t>(n_fft));
        for (int i = 0; i < n_fft; ++i) {
            const float hann = 0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(n_fft));
            window[static_cast<size_t>(i)] = std::sqrt(std::max(0.0f, hann));
        }
        // Compute exact COLA overlap sum over one hop period
        float col_sum = 0.0f;
        for (int off = 0; off < n_fft; off += hop) {
            col_sum += window[static_cast<size_t>(off)] * window[static_cast<size_t>(off)];
        }
        ola_norm = (col_sum > 1e-6f) ? (1.0f / col_sum) : 1.0f;

        fft_buf.resize(static_cast<size_t>(n_fft));
        y_tilde.resize(static_cast<size_t>(taps));
        u_vec.resize(static_cast<size_t>(taps));
        k_vec.resize(static_cast<size_t>(taps));
        spec_pow_cur.resize(static_cast<size_t>(n_bins));

        reset();
    }

    void reset() {
        in_fifo.assign(static_cast<size_t>(n_fft - hop), 0.0f);
        out_ola.assign(static_cast<size_t>(n_fft), 0.0f);
        spec_hist.assign(static_cast<size_t>(hist_len) * static_cast<size_t>(n_bins), ComplexF{0.0f, 0.0f});
        hist_head   = 0;
        frames_seen = 0;

        wpe_g.assign(static_cast<size_t>(n_bins) * static_cast<size_t>(taps), ComplexF{0.0f, 0.0f});
        wpe_p.assign(static_cast<size_t>(n_bins) * static_cast<size_t>(taps) * static_cast<size_t>(taps), ComplexF{0.0f, 0.0f});
        // Initialize P_f = init_p * I (scaled for variance-weighted WPE stability on dry vowels)
        constexpr float kInitP = 0.05f;
        for (int f = 0; f < n_bins; ++f) {
            ComplexF * pf = wpe_p.data() + static_cast<size_t>(f) * static_cast<size_t>(taps) * static_cast<size_t>(taps);
            for (int k = 0; k < taps; ++k) {
                pf[k * taps + k] = {kInitP, 0.0f};
            }
        }
        var_ema.assign(static_cast<size_t>(n_bins), 1e-5f);
        late_psd.assign(static_cast<size_t>(n_bins), 0.0f);
        cur_psd_ema.assign(static_cast<size_t>(n_bins), 0.0f);

        sum_in_pow       = 0.0;
        sum_out_pow      = 0.0;
        sum_tail_in_pow  = 0.0;
        sum_tail_out_pow = 0.0;
        sum_gain_db      = 0.0;
        frames_done  = 0;
        total_ms     = 0.0;
        total_in_smp = 0;
    }

    void process_frame(const float * frame_in, float * out_hop) {
        // 1. Window + forward FFT
        for (int i = 0; i < n_fft; ++i) {
            fft_buf[static_cast<size_t>(i)] = {frame_in[i] * window[static_cast<size_t>(i)], 0.0f};
        }
        fft_radix2(fft_buf, false);

        // Compute broadband mean power for speech-variance floor scaling
        double frame_in_pow = 0.0;
        for (int f = 0; f < n_bins; ++f) {
            const float p = c_mag2(fft_buf[static_cast<size_t>(f)]);
            spec_pow_cur[static_cast<size_t>(f)] = p;
            frame_in_pow += static_cast<double>(p);
        }
        const float mean_bin_pow = static_cast<float>(frame_in_pow / static_cast<double>(n_bins));
        const float var_floor    = std::max(1e-6f, 0.25f * mean_bin_pow);

        const int K = taps;
        const bool wpe_ready = (frames_seen >= delay);
        // Maximum tap index actually populated so early frames stay clean
        const int avail_taps = std::min(K, std::max(0, frames_seen - delay + 1));

        // 2. Per-bin Online RLS-WPE + Causal Lebart Late-Tail Wiener Suppression
        double frame_out_pow = 0.0;
        double frame_gain_db = 0.0;

        // Precompute ring buffer slot indices for delayed regressor [t - delay .. t - delay - K + 1]
        int slot_idx[20];
        for (int k = 0; k < K; ++k) {
            int s = hist_head - delay - k;
            while (s < 0) s += hist_len;
            slot_idx[k] = s;
        }
        // Delayed frame for Lebart late-reverb model (starts >= 48 ms behind current frame so direct
        // speech attacks stay crisp while true >48 ms late room tails are suppressed cleanly!)
        const int late_tap_idx = std::min(K - 1, 3);
        const int late_slot    = slot_idx[late_tap_idx];

        // Compute current-frame spectrum before mutating fft_buf (stored into ring after processing)
        for (int f = 0; f < n_bins; ++f) {
            const ComplexF x_cur = fft_buf[static_cast<size_t>(f)];

            ComplexF e_cur = x_cur;
            if (wpe_ready && strength > 0.0f && f >= 1 && f < n_bins - 1) {
                ComplexF * gf = wpe_g.data() + static_cast<size_t>(f) * static_cast<size_t>(K);
                ComplexF * pf = wpe_p.data() + static_cast<size_t>(f) * static_cast<size_t>(K) * static_cast<size_t>(K);

                // Gather delayed regressor y_tilde and compute predicted late reverb pred = g^H * y_tilde
                ComplexF pred{0.0f, 0.0f};
                float reg_pow = 0.0f;
                for (int k = 0; k < avail_taps; ++k) {
                    const ComplexF yk = spec_hist[static_cast<size_t>(slot_idx[k]) * static_cast<size_t>(n_bins) + static_cast<size_t>(f)];
                    y_tilde[static_cast<size_t>(k)] = yk;
                    reg_pow += c_mag2(yk);
                    pred = c_add(pred, c_conj_mul(gf[k], yk));
                }
                for (int k = avail_taps; k < K; ++k) {
                    y_tilde[static_cast<size_t>(k)] = {0.0f, 0.0f};
                }

                // Clamp predicted late-reverb magnitude to <= 0.85 * |x_cur| to prevent
                // destructive over-subtraction of dry tonal harmonics during fast adaptation.
                const float x_pow_f   = spec_pow_cur[static_cast<size_t>(f)];
                const float pred_pow  = c_mag2(pred);
                const float max_pred2 = 0.72f * x_pow_f;
                if (pred_pow > max_pred2 && pred_pow > 1e-12f) {
                    const float psc = std::sqrt(max_pred2 / pred_pow);
                    pred.re *= psc;
                    pred.im *= psc;
                }

                // Prior dereverberated error
                e_cur = c_sub(x_cur, pred);

                // Speech-attack-preserving variance weight lambda_f(t) (with 3-bin smoothing).
                // Higher lambda during direct speech attacks slows WPE step so vowels stay intact!
                const float e_pow = c_mag2(e_cur);
                const float nb_pow = 0.5f * std::max(e_pow, x_pow_f) +
                                     0.25f * spec_pow_cur[static_cast<size_t>(f - 1)] +
                                     0.25f * spec_pow_cur[static_cast<size_t>(f + 1)];
                var_ema[static_cast<size_t>(f)] = 0.65f * var_ema[static_cast<size_t>(f)] + 0.35f * nb_pow;
                const float lambda_f = std::max(var_ema[static_cast<size_t>(f)], var_floor);

                // Freeze RLS update on dead silence so P_f never blows up during 24/7 idle listening!
                if (reg_pow > 1e-6f) {
                    // u = P * y_tilde
                    float y_p_y = 0.0f;
                    for (int r = 0; r < K; ++r) {
                        ComplexF acc{0.0f, 0.0f};
                        const ComplexF * prow = pf + static_cast<size_t>(r) * static_cast<size_t>(K);
                        for (int c = 0; c < K; ++c) {
                            acc = c_add(acc, c_mul(prow[c], y_tilde[static_cast<size_t>(c)]));
                        }
                        u_vec[static_cast<size_t>(r)] = acc;
                        y_p_y += y_tilde[static_cast<size_t>(r)].re * acc.re +
                                 y_tilde[static_cast<size_t>(r)].im * acc.im;
                    }
                    const float denom = alpha * lambda_f + std::max(0.0f, y_p_y) + 1e-6f;
                    const float inv_denom = (std::isfinite(denom) && denom > 1e-9f) ? (1.0f / denom) : 0.0f;

                    // k_vec = u / denom, g <- g + k_vec * conj(e_cur)
                    float g_norm2 = 0.0f;
                    bool finite_ok = std::isfinite(e_cur.re) && std::isfinite(e_cur.im) && inv_denom > 0.0f;
                    if (finite_ok) {
                        for (int r = 0; r < K; ++r) {
                            const ComplexF kr = c_scale(u_vec[static_cast<size_t>(r)], inv_denom);
                            k_vec[static_cast<size_t>(r)] = kr;
                            gf[r] = c_add(gf[r], c_mul_conj(kr, e_cur));
                            // Gentle weight leakage keeps dry speech correlation near unity
                            gf[r].re *= 0.9980f;
                            gf[r].im *= 0.9980f;
                            if (!std::isfinite(gf[r].re) || !std::isfinite(gf[r].im)) {
                                finite_ok = false;
                                break;
                            }
                            g_norm2 += c_mag2(gf[r]);
                        }
                    }
                    if (!finite_ok) {
                        // Unconditional self-healing reset if numerical instability ever occurs
                        for (int r = 0; r < K; ++r) {
                            gf[r] = {0.0f, 0.0f};
                            ComplexF * prow = pf + static_cast<size_t>(r) * static_cast<size_t>(K);
                            for (int c = 0; c < K; ++c) prow[c] = {(r == c) ? 0.05f : 0.0f, 0.0f};
                        }
                        e_cur = x_cur;
                    } else {
                        // Unconditional norm cap prevents runaway filter feedback on tonal/clipped inputs
                        constexpr float kMaxFilterNorm2 = 1.0f;
                        if (g_norm2 > kMaxFilterNorm2) {
                            const float sc = std::sqrt(kMaxFilterNorm2 / g_norm2);
                            for (int r = 0; r < K; ++r) {
                                gf[r].re *= sc;
                                gf[r].im *= sc;
                            }
                        }

                        // P <- (1/alpha) * (P - k * u^H) + diagonal regularization,
                        // followed by exact Hermitian symmetrization + Cauchy-Schwarz off-diagonal clamp
                        // so P remains strictly positive-semidefinite & finite over 24/7 infinite streams!
                        constexpr float kDiagFloor = 1e-3f;
                        constexpr float kDiagCap   = 2.0f;
                        for (int r = 0; r < K; ++r) {
                            ComplexF * prow = pf + static_cast<size_t>(r) * static_cast<size_t>(K);
                            const ComplexF kr = k_vec[static_cast<size_t>(r)];
                            for (int c = 0; c < K; ++c) {
                                const ComplexF ku = c_mul_conj(kr, u_vec[static_cast<size_t>(c)]);
                                prow[c].re = (prow[c].re - ku.re) * inv_alpha;
                                prow[c].im = (prow[c].im - ku.im) * inv_alpha;
                            }
                            prow[r].im = 0.0f;
                            prow[r].re = std::isfinite(prow[r].re)
                                ? std::clamp(prow[r].re + kDiagFloor, kDiagFloor, kDiagCap)
                                : 0.05f;
                        }
                        for (int r = 0; r < K; ++r) {
                            const float dr = pf[r * K + r].re;
                            for (int c = r + 1; c < K; ++c) {
                                const float dc = pf[c * K + c].re;
                                ComplexF & prc = pf[r * K + c];
                                ComplexF & pcr = pf[c * K + r];
                                float sym_re = 0.5f * (prc.re + pcr.re);
                                float sym_im = 0.5f * (prc.im - pcr.im);
                                if (!std::isfinite(sym_re) || !std::isfinite(sym_im)) {
                                    sym_re = 0.0f;
                                    sym_im = 0.0f;
                                }
                                const float max_mag = 0.88f * std::sqrt(dr * dc);
                                const float mag2    = sym_re * sym_re + sym_im * sym_im;
                                if (mag2 > max_mag * max_mag && mag2 > 1e-18f) {
                                    const float sc = max_mag / std::sqrt(mag2);
                                    sym_re *= sc;
                                    sym_im *= sc;
                                }
                                prc = {sym_re, sym_im};
                                pcr = {sym_re, -sym_im};
                            }
                        }
                    }
                }
            }

            // Stage-2: Causal Lebart spectral late-reverb tail suppression (catches >60 ms RT60 tails
            // while scaling delayed energy by a realistic diffuse-reverb coupling factor so dry speech
            // consonants and clean close-mic utterances stay near 0 dB gain!)
            float post_gain = 1.0f;
            if (late_beta > 0.0f && strength > 0.0f && frames_seen >= delay + late_tap_idx) {
                const ComplexF x_del = spec_hist[static_cast<size_t>(late_slot) * static_cast<size_t>(n_bins) + static_cast<size_t>(f)];
                const float del_pow = c_mag2(x_del);
                const float e_pow   = c_mag2(e_cur);

                // Smooth current bin power to eliminate frame-to-frame Rayleigh fading variance
                const float sm_cur = 0.45f * cur_psd_ema[static_cast<size_t>(f)] + 0.55f * e_pow;
                cur_psd_ema[static_cast<size_t>(f)] = sm_cur;

                // Track exponentially decaying reverberant tail envelope from >=48 ms delayed energy
                const float decayed = late_decay * late_psd[static_cast<size_t>(f)];
                late_psd[static_cast<size_t>(f)] = std::max(decayed, 0.95f * del_pow);

                // Dry vowel / attack guard: ONLY suppress when smoothed current bin energy is clearly
                // inside a decaying late-reverb tail (ref_late > 1.35 * sm_cur).
                const float ref_late = late_psd[static_cast<size_t>(f)];
                if (sm_cur > 1e-10f && ref_late > sm_cur * 1.35f) {
                    const float ratio     = ref_late / (sm_cur + 1e-9f);
                    const float tail_conf = std::clamp((ratio - 1.35f) / 0.80f, 0.0f, 1.0f);
                    const float sub       = std::min(0.96f, tail_conf * late_beta * std::min(ratio, 3.8f));
                    const float raw_g     = std::sqrt(std::max(min_gain * min_gain, 1.0f - sub));
                    post_gain = std::clamp(raw_g, min_gain, 1.0f);
                }
            }

            // Phase-preserving WPE blend followed by strength-scaled multiplicative late-tail Wiener gain
            const ComplexF y_wpe{
                (1.0f - strength) * x_cur.re + strength * e_cur.re,
                (1.0f - strength) * x_cur.im + strength * e_cur.im
            };
            const float eff_gain = 1.0f - strength * (1.0f - post_gain);
            const ComplexF y_out = c_scale(y_wpe, eff_gain);

            // Save ORIGINAL (pre-dereverb) STFT bin into history ring for causal prediction
            spec_hist[static_cast<size_t>(hist_head) * static_cast<size_t>(n_bins) + static_cast<size_t>(f)] = x_cur;
            fft_buf[static_cast<size_t>(f)] = y_out;

            const float out_p = c_mag2(y_out);
            frame_out_pow += static_cast<double>(out_p);
            if (post_gain < 0.99f) {
                sum_tail_in_pow  += static_cast<double>(spec_pow_cur[static_cast<size_t>(f)]);
                sum_tail_out_pow += static_cast<double>(out_p);
            }
            frame_gain_db += 20.0 * std::log10(std::max(1e-4, static_cast<double>(post_gain)));
        }

        // Enforce Hermitian symmetry for real-valued inverse FFT
        fft_buf[0].im = 0.0f;
        fft_buf[static_cast<size_t>(n_fft / 2)].im = 0.0f;
        for (int f = 1; f < n_fft / 2; ++f) {
            fft_buf[static_cast<size_t>(n_fft - f)] = {
                fft_buf[static_cast<size_t>(f)].re,
                -fft_buf[static_cast<size_t>(f)].im
            };
        }

        // 3. Inverse FFT + sqrt-Hann WOLA synthesis
        fft_radix2(fft_buf, true);
        for (int i = 0; i < n_fft; ++i) {
            out_ola[static_cast<size_t>(i)] += fft_buf[static_cast<size_t>(i)].re * window[static_cast<size_t>(i)] * ola_norm;
        }
        std::memcpy(out_hop, out_ola.data(), static_cast<size_t>(hop) * sizeof(float));
        std::memmove(out_ola.data(), out_ola.data() + hop, static_cast<size_t>(n_fft - hop) * sizeof(float));
        std::memset(out_ola.data() + (n_fft - hop), 0, static_cast<size_t>(hop) * sizeof(float));

        hist_head = (hist_head + 1) % hist_len;
        ++frames_seen;
        ++frames_done;
        sum_in_pow  += frame_in_pow;
        sum_out_pow += frame_out_pow;
        sum_gain_db += frame_gain_db / static_cast<double>(n_bins);
    }
};

OnlineDereverberator::OnlineDereverberator(DereverbConfig cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

OnlineDereverberator::~OnlineDereverberator() = default;
OnlineDereverberator::OnlineDereverberator(OnlineDereverberator &&) noexcept = default;
OnlineDereverberator & OnlineDereverberator::operator=(OnlineDereverberator &&) noexcept = default;

void OnlineDereverberator::reset() {
    impl_->reset();
}

const DereverbConfig & OnlineDereverberator::config() const noexcept {
    return impl_->cfg;
}

std::vector<float> OnlineDereverberator::process(std::span<const float> audio_f32) {
    if (audio_f32.empty()) return {};
    const auto t0 = std::chrono::steady_clock::now();
    impl_->total_in_smp += audio_f32.size();

    impl_->in_fifo.insert(impl_->in_fifo.end(), audio_f32.begin(), audio_f32.end());
    const int n_fft = impl_->n_fft;
    const int hop   = impl_->hop;

    std::vector<float> out;
    if (static_cast<int>(impl_->in_fifo.size()) >= n_fft) {
        const size_t n_frames = (impl_->in_fifo.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop) + 1u;
        out.resize(n_frames * static_cast<size_t>(hop));
        size_t rd = 0;
        for (size_t fi = 0; fi < n_frames; ++fi) {
            impl_->process_frame(impl_->in_fifo.data() + rd, out.data() + fi * static_cast<size_t>(hop));
            rd += static_cast<size_t>(hop);
        }
        impl_->in_fifo.erase(impl_->in_fifo.begin(), impl_->in_fifo.begin() + static_cast<std::ptrdiff_t>(rd));
    }
    impl_->total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<int16_t> OnlineDereverberator::process_pcm16(std::span<const int16_t> audio_pcm16) {
    if (audio_pcm16.empty()) return {};
    std::vector<float> f32(audio_pcm16.size());
    for (size_t i = 0; i < audio_pcm16.size(); ++i) {
        f32[i] = static_cast<float>(audio_pcm16[i]) / 32768.0f;
    }
    auto out_f = process(f32);
    std::vector<int16_t> out_i16(out_f.size());
    for (size_t i = 0; i < out_f.size(); ++i) {
        out_i16[i] = static_cast<int16_t>(std::lround(std::clamp(out_f[i] * 32767.0f, -32768.0f, 32767.0f)));
    }
    return out_i16;
}

std::vector<float> OnlineDereverberator::flush() {
    const auto t0 = std::chrono::steady_clock::now();
    // Push n_fft zeros to drain WOLA group delay (n_fft - hop samples)
    std::vector<float> pad(static_cast<size_t>(impl_->n_fft), 0.0f);
    auto tail = process(pad);
    impl_->total_in_smp -= std::min(impl_->total_in_smp, pad.size());
    impl_->total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    impl_->reset();
    return tail;
}

std::vector<float> OnlineDereverberator::process_offline(
    std::span<const float> audio_f32,
    DereverbStats *        out_stats) {
    if (audio_f32.empty()) {
        if (out_stats) *out_stats = {};
        return {};
    }
    reset();
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = audio_f32.size();
    const size_t delay_smp = static_cast<size_t>(impl_->n_fft - impl_->hop);

    // Pad end by n_fft + hop so WOLA drains completely and exact length n is preserved after delay compensation
    std::vector<float> padded(n + delay_smp + static_cast<size_t>(impl_->hop), 0.0f);
    std::memcpy(padded.data(), audio_f32.data(), n * sizeof(float));

    auto streamed = process(padded);
    impl_->total_in_smp = n;
    impl_->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> aligned(n, 0.0f);
    if (streamed.size() > delay_smp) {
        const size_t copy_n = std::min(n, streamed.size() - delay_smp);
        std::memcpy(aligned.data(), streamed.data() + delay_smp, copy_n * sizeof(float));
    }
    if (out_stats) {
        *out_stats = stats();
    }
    return aligned;
}

DereverbStats OnlineDereverberator::stats() const noexcept {
    DereverbStats s;
    s.frames_processed = impl_->frames_done;
    s.total_ms         = impl_->total_ms;
    s.audio_s          = static_cast<double>(impl_->total_in_smp) / static_cast<double>(impl_->cfg.sample_rate);
    if (impl_->frames_done > 0) {
        s.avg_gain_db = impl_->sum_gain_db / static_cast<double>(impl_->frames_done);
        if (impl_->sum_tail_in_pow > 1e-12 && impl_->sum_tail_out_pow > 1e-12) {
            s.late_tail_suppression_db = 10.0 * std::log10(impl_->sum_tail_in_pow / impl_->sum_tail_out_pow);
        } else if (impl_->sum_in_pow > 1e-12 && impl_->sum_out_pow > 1e-12) {
            s.late_tail_suppression_db = 10.0 * std::log10(impl_->sum_in_pow / impl_->sum_out_pow);
        }
    }
    return s;
}

} // namespace llama_voice::dsp
