#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llama_voice::dsp {

struct StudioFxConfig {
    float sample_rate_hz     = 24000.0f;
    float highpass_hz        = 75.0f;
    float highpass_q         = 0.70710678f;  // 2nd-order Butterworth
    float eq_freq_hz         = 240.0f;
    float eq_q               = 1.2f;
    float eq_gain_db         = -1.0f;
    float limiter_ceiling    = 0.92f;
    float limiter_attack_ms  = 1.0f;
    float limiter_release_ms = 50.0f;
};

struct BiquadState {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
    float a1 = 0.0f, a2 = 0.0f;
    float z1 = 0.0f, z2 = 0.0f;

    void reset() noexcept { z1 = 0.0f; z2 = 0.0f; }
    float process(float x) noexcept;
};

class StudioFxChain {
public:
    explicit StudioFxChain(StudioFxConfig cfg = {});

    void reset() noexcept;

    // In-place mono float32 processing (replaces ffmpeg STUDIO_AF subprocess).
    void process_inplace(std::span<float> samples) noexcept;

    // Convert processed/raw mono float32 [-1, 1] audio to little-endian PCM16.
    static void float_to_pcm16(std::span<const float> in, std::vector<int16_t> & out);

private:
    StudioFxConfig cfg_;
    BiquadState    hp_;
    BiquadState    eq_;
    float          env_            = 0.0f;
    float          attack_coeff_   = 0.0f;
    float          release_coeff_  = 0.0f;
};

} // namespace llama_voice::dsp
