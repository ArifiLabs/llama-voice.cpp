#include "llama_voice/studio_fx.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace llama_voice::dsp {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

BiquadState make_highpass(float fs, float f0, float q) noexcept {
    BiquadState s;
    const float w0    = 2.0f * kPi * (f0 / fs);
    const float cosw  = std::cos(w0);
    const float sinw  = std::sin(w0);
    const float alpha = sinw / (2.0f * q);
    const float a0    = 1.0f + alpha;

    s.b0 = ((1.0f + cosw) * 0.5f) / a0;
    s.b1 = (-(1.0f + cosw)) / a0;
    s.b2 = ((1.0f + cosw) * 0.5f) / a0;
    s.a1 = (-2.0f * cosw) / a0;
    s.a2 = (1.0f - alpha) / a0;
    return s;
}

BiquadState make_peaking_eq(float fs, float f0, float q, float gain_db) noexcept {
    BiquadState s;
    const float A     = std::pow(10.0f, gain_db / 40.0f);
    const float w0    = 2.0f * kPi * (f0 / fs);
    const float cosw  = std::cos(w0);
    const float sinw  = std::sin(w0);
    const float alpha = sinw / (2.0f * q);
    const float a0    = 1.0f + alpha / A;

    s.b0 = (1.0f + alpha * A) / a0;
    s.b1 = (-2.0f * cosw) / a0;
    s.b2 = (1.0f - alpha * A) / a0;
    s.a1 = (-2.0f * cosw) / a0;
    s.a2 = (1.0f - alpha / A) / a0;
    return s;
}

BiquadState make_low_shelf(float fs, float f0, float slope, float gain_db) noexcept {
    BiquadState s;
    const float A     = std::pow(10.0f, gain_db / 40.0f);
    const float w0    = 2.0f * kPi * (f0 / fs);
    const float cosw  = std::cos(w0);
    const float sinw  = std::sin(w0);
    const float alpha = (sinw * 0.5f) * std::sqrt(std::max(0.0f, (A + 1.0f / A) * (1.0f / slope - 1.0f) + 2.0f));
    const float two_sqrtA_alpha = 2.0f * std::sqrt(A) * alpha;

    const float a0 = (A + 1.0f) + (A - 1.0f) * cosw + two_sqrtA_alpha;
    s.b0 = (A * ((A + 1.0f) - (A - 1.0f) * cosw + two_sqrtA_alpha)) / a0;
    s.b1 = (2.0f * A * ((A - 1.0f) - (A + 1.0f) * cosw)) / a0;
    s.b2 = (A * ((A + 1.0f) - (A - 1.0f) * cosw - two_sqrtA_alpha)) / a0;
    s.a1 = (-2.0f * ((A - 1.0f) + (A + 1.0f) * cosw)) / a0;
    s.a2 = ((A + 1.0f) + (A - 1.0f) * cosw - two_sqrtA_alpha) / a0;
    return s;
}

BiquadState make_high_shelf(float fs, float f0, float slope, float gain_db) noexcept {
    BiquadState s;
    const float A     = std::pow(10.0f, gain_db / 40.0f);
    const float w0    = 2.0f * kPi * (f0 / fs);
    const float cosw  = std::cos(w0);
    const float sinw  = std::sin(w0);
    const float alpha = (sinw * 0.5f) * std::sqrt(std::max(0.0f, (A + 1.0f / A) * (1.0f / slope - 1.0f) + 2.0f));
    const float two_sqrtA_alpha = 2.0f * std::sqrt(A) * alpha;

    const float a0 = (A + 1.0f) - (A - 1.0f) * cosw + two_sqrtA_alpha;
    s.b0 = (A * ((A + 1.0f) + (A - 1.0f) * cosw + two_sqrtA_alpha)) / a0;
    s.b1 = (-2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosw)) / a0;
    s.b2 = (A * ((A + 1.0f) + (A - 1.0f) * cosw - two_sqrtA_alpha)) / a0;
    s.a1 = (2.0f * ((A - 1.0f) - (A + 1.0f) * cosw)) / a0;
    s.a2 = ((A + 1.0f) - (A - 1.0f) * cosw - two_sqrtA_alpha) / a0;
    return s;
}

inline float soft_knee_limit_mag(float mag, float knee, float ceiling) noexcept {
    if (mag <= knee) return mag;
    const float span = std::max(ceiling - knee, 1e-5f);
    return knee + span * std::tanh((mag - knee) / span);
}

} // namespace

float BiquadState::process(float x) noexcept {
    // Direct Form II Transposed for numerical stability on float32.
    const float y = b0 * x + z1;
    z1            = b1 * x - a1 * y + z2;
    z2            = b2 * x - a2 * y;
    return y;
}

StudioFxChain::StudioFxChain(StudioFxConfig cfg) : cfg_(cfg) {
    const float fs = std::max(8000.0f, cfg_.sample_rate_hz);
    hp_ = make_highpass(fs, std::min(cfg_.highpass_hz, 0.40f * fs), cfg_.highpass_q);
    eq_ = make_peaking_eq(fs, std::min(cfg_.eq_freq_hz, 0.40f * fs), cfg_.eq_q, cfg_.eq_gain_db);

    use_warmth_ = (std::fabs(cfg_.warmth_db) > 1e-3f) && (cfg_.warmth_hz > 20.0f) && (cfg_.warmth_hz < 0.40f * fs);
    if (use_warmth_) {
        warmth_ = make_low_shelf(fs, cfg_.warmth_hz, 0.7071f, cfg_.warmth_db);
    }

    use_presence_ = (std::fabs(cfg_.presence_db) > 1e-3f) && (cfg_.presence_hz > 200.0f) && (cfg_.presence_hz < 0.45f * fs);
    if (use_presence_) {
        presence_ = make_peaking_eq(fs, cfg_.presence_hz, std::max(0.2f, cfg_.presence_q), cfg_.presence_db);
    }

    use_de_harsh_ = (std::fabs(cfg_.de_harsh_db) > 1e-3f) && (cfg_.de_harsh_hz > 500.0f) && (cfg_.de_harsh_hz < 0.45f * fs);
    if (use_de_harsh_) {
        de_harsh_ = make_high_shelf(fs, cfg_.de_harsh_hz, 0.7071f, cfg_.de_harsh_db);
    }

    use_comp_ = (cfg_.comp_ratio > 1.01f) && (cfg_.comp_threshold_db < -0.5f);
    if (use_comp_) {
        const float c_att = std::max(1.0f, fs * (std::max(0.5f, cfg_.comp_attack_ms) * 1e-3f));
        const float c_rel = std::max(1.0f, fs * (std::max(5.0f, cfg_.comp_release_ms) * 1e-3f));
        comp_attack_coeff_  = std::exp(-1.0f / c_att);
        comp_release_coeff_ = std::exp(-1.0f / c_rel);
        comp_thresh_lin_    = std::pow(10.0f, cfg_.comp_threshold_db / 20.0f);
        comp_slope_         = (1.0f / cfg_.comp_ratio) - 1.0f;
        comp_makeup_lin_    = std::pow(10.0f, cfg_.comp_makeup_db / 20.0f);
    }

    const float attack_samples  = std::max(1.0f, fs * (cfg_.limiter_attack_ms * 1e-3f));
    const float release_samples = std::max(1.0f, fs * (cfg_.limiter_release_ms * 1e-3f));
    attack_coeff_               = std::exp(-1.0f / attack_samples);
    release_coeff_              = std::exp(-1.0f / release_samples);
}

void StudioFxChain::reset() noexcept {
    hp_.reset();
    warmth_.reset();
    eq_.reset();
    presence_.reset();
    de_harsh_.reset();
    comp_env_ = 0.0f;
    env_ = 0.0f;
}

void StudioFxChain::process_inplace(std::span<float> samples) noexcept {
    const float ceiling = std::clamp(cfg_.limiter_ceiling, 0.1f, 0.999f);
    const float knee    = ceiling * std::clamp(cfg_.limiter_knee, 0.5f, 0.98f);
    for (float & s : samples) {
        if (!std::isfinite(s)) {
            s = 0.0f;
        }
        float y = hp_.process(s);
        if (use_warmth_) {
            y = warmth_.process(y);
        }
        y = eq_.process(y);
        if (use_presence_) {
            y = presence_.process(y);
        }
        if (use_de_harsh_) {
            y = de_harsh_.process(y);
        }
        if (use_comp_) {
            const float abs_y = std::fabs(y);
            if (abs_y > comp_env_) {
                comp_env_ = comp_attack_coeff_ * comp_env_ + (1.0f - comp_attack_coeff_) * abs_y;
            } else {
                comp_env_ = comp_release_coeff_ * comp_env_ + (1.0f - comp_release_coeff_) * abs_y;
            }
            float gain = comp_makeup_lin_;
            if (comp_env_ > comp_thresh_lin_) {
                const float over = comp_env_ / comp_thresh_lin_;
                gain *= std::pow(over, comp_slope_);
            }
            y *= gain;
        }

        const float mag = std::fabs(y);
        if (mag > env_) {
            env_ = attack_coeff_ * env_ + (1.0f - attack_coeff_) * mag;
        } else {
            env_ = release_coeff_ * env_ + (1.0f - release_coeff_) * mag;
        }

        // Smooth envelope gain reduction above knee
        if (env_ > knee && env_ > 1e-9f) {
            const float target = soft_knee_limit_mag(env_, knee, ceiling);
            y *= (target / env_);
        }
        // Sample-level smooth tanh soft-knee saturation for instantaneous peaks (zero hard flat-top clipping)
        const float ymag = std::fabs(y);
        if (ymag > knee) {
            const float limited = soft_knee_limit_mag(ymag, knee, ceiling);
            y = (y >= 0.0f) ? limited : -limited;
        }
        s = std::clamp(y, -ceiling, ceiling);
    }
}

void StudioFxChain::apply_edge_fades(
    std::span<float> samples,
    float            sample_rate_hz,
    float            fade_in_ms,
    float            fade_out_ms) noexcept {
    if (samples.size() < 4 || sample_rate_hz <= 0.0f) return;
    const size_t n = samples.size();
    const size_t n_in = std::min(
        n / 2,
        static_cast<size_t>(std::max(0.0f, fade_in_ms) * 1e-3f * sample_rate_hz));
    const size_t n_out = std::min(
        n / 2,
        static_cast<size_t>(std::max(0.0f, fade_out_ms) * 1e-3f * sample_rate_hz));

    if (n_in > 0) {
        const float inv = kPi / static_cast<float>(n_in);
        for (size_t i = 0; i < n_in; ++i) {
            const float w = 0.5f * (1.0f - std::cos((static_cast<float>(i) + 0.5f) * inv));
            samples[i] *= w;
        }
    }
    if (n_out > 0) {
        const float inv = kPi / static_cast<float>(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            const float w = 0.5f * (1.0f - std::cos((static_cast<float>(i) + 0.5f) * inv));
            samples[n - 1 - i] *= w;
        }
    }
}

void StudioFxChain::apply_smooth_tail_fade(
    std::span<float> samples,
    float            sample_rate_hz,
    float            fade_in_ms,
    float            min_fade_out_ms,
    float            max_fade_out_ms) noexcept {
    if (samples.size() < 16 || sample_rate_hz <= 0.0f) return;
    const size_t n = samples.size();
    if (fade_in_ms > 0.0f) {
        apply_edge_fades(samples, sample_rate_hz, fade_in_ms, 0.0f);
    }
    const size_t min_n = static_cast<size_t>(std::max(0.0f, min_fade_out_ms) * 1e-3f * sample_rate_hz);
    const size_t max_n = std::max(min_n, static_cast<size_t>(std::max(0.0f, max_fade_out_ms) * 1e-3f * sample_rate_hz));
    if (max_n == 0) return;

    // Locate the end of active vocal energy (20 ms RMS > 0.050 ~= -26 dBFS, PCM16 ~1638) so spoken
    // words stay 100% untouched while cinematic room ambiance/reverb dissolves smoothly to 0.
    const size_t win = std::max<size_t>(1, static_cast<size_t>(0.020f * sample_rate_hz));
    size_t last_vocal_end = 0;
    for (size_t end = n; end > 0; ) {
        const size_t start = (end > win) ? (end - win) : 0;
        double sum2 = 0.0;
        for (size_t i = start; i < end; ++i) {
            const float v = samples[i];
            if (std::isfinite(v)) sum2 += static_cast<double>(v) * static_cast<double>(v);
        }
        const float win_rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(end - start)));
        if (win_rms > 0.050f) {
            last_vocal_end = end;
            break;
        }
        end = start;
    }

    size_t n_out = 0;
    if (last_vocal_end == 0) {
        // Entire buffer is low-level ambiance/decay (e.g. a 200 ms Wyoming tail-hold buffer):
        // dissolve the full ambiance window smoothly without halving it.
        n_out = std::min(n, max_n);
    } else if (last_vocal_end < n) {
        const size_t tail_avail = n - last_vocal_end;
        if (tail_avail >= min_n) {
            // Pure non-vocal decay tail: fade up to max_n without touching vocal energy.
            n_out = std::min(tail_avail, max_n);
        } else {
            // Short decay tail: fade at least min_n (bounded to n/2 if short buffer).
            n_out = std::min(min_n, std::max(tail_avail, n / 2));
        }
    } else {
        // Vocal energy reaches the final 20 ms window: gentle bounded fade to eliminate click/cutoff.
        n_out = std::min(min_n, n / 2);
    }
    if (n_out > 0) {
        const float inv = kPi / static_cast<float>(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            const float w = 0.5f * (1.0f - std::cos((static_cast<float>(i) + 0.5f) * inv));
            samples[n - 1 - i] *= w;
        }
    }
}

void StudioFxChain::trim_edge_silence(
    std::vector<float> & samples,
    float                sample_rate_hz,
    float                thresh,
    float                keep_lead_ms,
    float                keep_trail_ms) {
    if (samples.size() < 64 || sample_rate_hz <= 0.0f) return;
    size_t first = samples.size();
    size_t last  = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        const float x = samples[i];
        if (std::isfinite(x) && std::fabs(x) > thresh) {
            if (first == samples.size()) first = i;
            last = i;
        }
    }
    if (first >= samples.size() || last < first) return;
    const size_t lead_n  = static_cast<size_t>(std::max(0.0f, keep_lead_ms) * 1e-3f * sample_rate_hz);
    const size_t trail_n = static_cast<size_t>(std::max(0.0f, keep_trail_ms) * 1e-3f * sample_rate_hz);
    const size_t start   = (first > lead_n) ? (first - lead_n) : 0;
    const size_t end     = std::min(samples.size(), last + 1 + trail_n);
    if (start == 0 && end == samples.size()) return;
    if (start > 0) {
        samples.erase(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(start));
    }
    const size_t new_len = end - start;
    if (new_len < samples.size()) {
        samples.resize(new_len);
    }
}

float StudioFxChain::compute_speech_gain(
    std::span<const float> samples,
    float                  target_rms,
    float                  max_gain_db,
    float                  min_gain_db,
    float                  peak_headroom) noexcept {
    if (samples.empty() || target_rms <= 0.0f) return 1.0f;

    double all_sum = 0.0;
    double act_sum = 0.0;
    size_t act_cnt = 0;
    float  peak    = 0.0f;

    for (float x : samples) {
        if (!std::isfinite(x)) continue;
        const float ax = std::fabs(x);
        if (ax > peak) peak = ax;
        const double x2 = static_cast<double>(x) * static_cast<double>(x);
        all_sum += x2;
        if (ax > 0.01f) {
            act_sum += x2;
            ++act_cnt;
        }
    }
    if (peak < 1e-4f) return 1.0f;

    const float all_rms = static_cast<float>(std::sqrt(all_sum / static_cast<double>(samples.size())));
    const float active_rms = (act_cnt >= 160)
        ? static_cast<float>(std::sqrt(act_sum / static_cast<double>(act_cnt)))
        : all_rms;
    if (active_rms < 1e-4f) return 1.0f;

    const float max_g = std::pow(10.0f, max_gain_db / 20.0f);
    const float min_g = std::pow(10.0f, min_gain_db / 20.0f);
    float gain = std::clamp(target_rms / active_rms, min_g, max_g);
    const float peak_cap = peak_headroom / std::max(peak, 1e-6f);
    if (gain > peak_cap) gain = peak_cap;
    return std::max(gain, min_g);
}

float StudioFxChain::level_speech_rms(
    std::span<float> samples,
    float            target_rms,
    float            max_gain_db,
    float            min_gain_db,
    float            peak_headroom) noexcept {
    const float gain = compute_speech_gain(samples, target_rms, max_gain_db, min_gain_db, peak_headroom);
    if (std::fabs(gain - 1.0f) > 1e-4f) {
        for (float & x : samples) {
            if (std::isfinite(x)) x *= gain;
        }
    }
    return gain;
}

void StudioFxChain::join_with_room_air(
    std::vector<float> &   dst,
    std::span<const float> src,
    float                  sample_rate_hz,
    float                  gap_ms,
    float                  xfade_ms) {
    if (src.empty()) return;
    if (dst.empty() || sample_rate_hz <= 0.0f) {
        dst.insert(dst.end(), src.begin(), src.end());
        return;
    }

    const size_t xf_req = static_cast<size_t>(std::max(0.0f, xfade_ms) * 1e-3f * sample_rate_hz);
    const size_t gap_n  = static_cast<size_t>(std::max(0.0f, gap_ms) * 1e-3f * sample_rate_hz);

    if (gap_n == 0) {
        const size_t ov = std::min({xf_req, dst.size() / 2, src.size() / 2});
        if (ov >= 8) {
            const size_t base = dst.size() - ov;
            const float inv = (0.5f * kPi) / static_cast<float>(ov);
            for (size_t i = 0; i < ov; ++i) {
                const float th = (static_cast<float>(i) + 0.5f) * inv;
                const float y  = dst[base + i] * std::cos(th) + src[i] * std::sin(th);
                dst[base + i]  = std::clamp(y, -0.98f, 0.98f);
            }
            dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(ov), src.end());
            return;
        }
        dst.insert(dst.end(), src.begin(), src.end());
        return;
    }

    // Estimate subtle edge room-air level from the quietest samples near the splice boundary.
    auto edge_floor_rms = [&](std::span<const float> s, bool from_end) -> float {
        const size_t win = std::min(s.size(), static_cast<size_t>(0.030f * sample_rate_hz));
        if (win == 0) return 0.0010f;
        const size_t off = from_end ? (s.size() - win) : 0;
        double sq = 0.0;
        for (size_t i = 0; i < win; ++i) {
            const float v = std::isfinite(s[off + i]) ? s[off + i] : 0.0f;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(sq / static_cast<double>(win)));
    };
    const float raw_floor = std::min(edge_floor_rms(dst, true), edge_floor_rms(src, false));
    // Keep room-air continuity whisper-subtle (-64 to -76 dBFS) so it never sounds like audible hiss.
    const float air_rms   = std::clamp(raw_floor * 0.35f, 0.00015f, 0.00060f);

    const size_t xf_l = std::min(xf_req, dst.size() / 2);
    const size_t xf_r = std::min(xf_req, src.size() / 2);
    const size_t bridge_len = xf_l + gap_n + xf_r;

    // Generate gentle warm low-passed room air (~1.2 kHz roll-off, deterministic xorshift).
    uint32_t rng = 0x51a7c3d1u ^ static_cast<uint32_t>(dst.size() * 2654435761u);
    const float alpha = std::exp(-2.0f * kPi * 1200.0f / std::max(8000.0f, sample_rate_hz));
    const float norm  = std::sqrt(std::max(1e-4f, 1.0f - alpha * alpha)) * 1.7320508f * air_rms;
    float lp = 0.0f;
    std::vector<float> air(bridge_len);
    for (size_t i = 0; i < bridge_len; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        const float u = (static_cast<float>(rng & 0x00ffffffu) / 8388608.0f) - 1.0f;
        lp = alpha * lp + (1.0f - alpha) * u;
        air[i] = lp * norm;
    }

    // Equal-power fade tail of dst into warm room air.
    if (xf_l >= 8) {
        const size_t base = dst.size() - xf_l;
        const float inv = (0.5f * kPi) / static_cast<float>(xf_l);
        for (size_t i = 0; i < xf_l; ++i) {
            const float th = (static_cast<float>(i) + 0.5f) * inv;
            dst[base + i]  = std::clamp(dst[base + i] * std::cos(th) + air[i] * std::sin(th), -0.98f, 0.98f);
        }
    }
    // Insert continuous warm room-air gap (never dead digital zero).
    dst.insert(dst.end(), air.begin() + static_cast<std::ptrdiff_t>(xf_l),
               air.begin() + static_cast<std::ptrdiff_t>(xf_l + gap_n));

    // Equal-power fade warm room air into head of src.
    if (xf_r >= 8) {
        const float inv = (0.5f * kPi) / static_cast<float>(xf_r);
        for (size_t i = 0; i < xf_r; ++i) {
            const float th = (static_cast<float>(i) + 0.5f) * inv;
            const float y  = air[xf_l + gap_n + i] * std::cos(th) + src[i] * std::sin(th);
            dst.push_back(std::clamp(y, -0.98f, 0.98f));
        }
        dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(xf_r), src.end());
    } else {
        dst.insert(dst.end(), src.begin(), src.end());
    }
}

void StudioFxChain::float_to_pcm16(std::span<const float> in, std::vector<int16_t> & out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        float x = std::isfinite(in[i]) ? std::clamp(in[i], -1.0f, 1.0f) : 0.0f;
        out[i]  = static_cast<int16_t>(std::lrintf(x * 32767.0f));
    }
}

} // namespace llama_voice::dsp
