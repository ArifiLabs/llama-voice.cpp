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

} // namespace

float BiquadState::process(float x) noexcept {
    // Direct Form II Transposed for numerical stability on float32.
    const float y = b0 * x + z1;
    z1            = b1 * x - a1 * y + z2;
    z2            = b2 * x - a2 * y;
    return y;
}

StudioFxChain::StudioFxChain(StudioFxConfig cfg) : cfg_(cfg) {
    hp_ = make_highpass(cfg_.sample_rate_hz, cfg_.highpass_hz, cfg_.highpass_q);
    eq_ = make_peaking_eq(cfg_.sample_rate_hz, cfg_.eq_freq_hz, cfg_.eq_q, cfg_.eq_gain_db);

    const float attack_samples  = std::max(1.0f, cfg_.sample_rate_hz * (cfg_.limiter_attack_ms * 1e-3f));
    const float release_samples = std::max(1.0f, cfg_.sample_rate_hz * (cfg_.limiter_release_ms * 1e-3f));
    attack_coeff_               = std::exp(-1.0f / attack_samples);
    release_coeff_              = std::exp(-1.0f / release_samples);
}

void StudioFxChain::reset() noexcept {
    hp_.reset();
    eq_.reset();
    env_ = 0.0f;
}

void StudioFxChain::process_inplace(std::span<float> samples) noexcept {
    const float ceiling = cfg_.limiter_ceiling;
    for (float & s : samples) {
        if (!std::isfinite(s)) {
            s = 0.0f;
        }
        float y = hp_.process(s);
        y       = eq_.process(y);

        const float mag = std::fabs(y);
        if (mag > env_) {
            env_ = attack_coeff_ * env_ + (1.0f - attack_coeff_) * mag;
        } else {
            env_ = release_coeff_ * env_ + (1.0f - release_coeff_) * mag;
        }

        const float peak = std::max(mag, env_);
        if (peak > ceiling && peak > 1e-9f) {
            y *= (ceiling / peak);
        }
        s = std::clamp(y, -ceiling, ceiling);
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
