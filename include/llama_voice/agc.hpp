#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace llama_voice::dsp {

struct AgcConfig {
    int   sample_rate        = 16000;
    float target_rms_db      = -18.0f; // Target active speech RMS (dBFS; sweet spot for openWakeWord & STT)
    float min_gain_db        = -6.0f;  // Gentle attenuation ceiling for loud close-mic shouts
    float max_gain_db        = 15.0f;  // Max boost (+15 dB ~= 5.6x) for quiet / far-field voices
    float speech_margin_db   = 8.0f;   // Frame must exceed denoised noise floor by >= margin to boost
    float min_speech_db      = -48.0f; // Absolute floor below which audio is treated as silence (gain -> 0 dB)
    float max_noise_floor_db = -38.0f; // Cap noise-floor tracker so sustained speech never pulls floor up
    float attack_ms          = 30.0f;  // Gain rise / downward leveling attack time (ms)
    float fast_attack_ms     = 8.0f;   // Rapid gain reduction on loud transients / shouts (ms)
    float release_ms         = 350.0f; // Smooth release back toward unity gain during silence (ms)
    float hold_ms            = 120.0f; // Hold active gain across short inter-syllable consonant gaps
    float limiter_knee       = 0.90f;  // Soft-knee peak limiter threshold (asymptotic ceiling = 0.98)
};

struct AgcStats {
    float current_gain_db = 0.0f;
    float noise_floor_db  = -60.0f;
    float last_rms_db     = -96.0f;
    bool  speech_active   = false;
};

// Pure C++20 causal Post-DPDFNet Speech-Gated Automatic Gain Control (AGC).
// Designed to run *after* neural speech enhancement (e.g. DPDFNet) where steady room/fan noise
// has already been removed: boosts distant/quiet human voices toward target_rms_db without
// pumping room silence or background hiss. Zero VRAM, zero heap allocation in hot path (<0.02 ms/80 ms).
class SpeechGatedAgc {
public:
    explicit SpeechGatedAgc(AgcConfig cfg = {});

    void reset();
    void set_config(AgcConfig cfg);
    const AgcConfig & config() const noexcept { return cfg_; }

    // Process causal float32 mono samples in place (range [-1, 1]).
    void process_inplace(std::span<float> samples) noexcept;

    // Convenience copy variant.
    void process(std::span<const float> in, std::span<float> out) noexcept;

    AgcStats stats() const noexcept;

private:
    void process_frame_inplace(float * data, size_t n) noexcept;

    AgcConfig cfg_;
    size_t    frame_samples_   = 160;   // 10 ms @ 16 kHz
    int       hold_frames_max_ = 12;    // 120 ms @ 10 ms/frame
    int       hold_left_       = 0;
    float     min_gain_lin_    = 0.5f;
    float     max_gain_lin_    = 5.623f;
    float     target_gain_db_  = 0.0f;
    float     current_gain_db_ = 0.0f;
    float     current_gain_    = 1.0f;
    float     noise_floor_db_  = -60.0f;
    float     last_rms_db_     = -96.0f;
    bool      speech_active_   = false;
    float     alpha_attack_    = 0.25f;
    float     alpha_fast_atk_  = 0.70f;
    float     alpha_release_   = 0.03f;
};

} // namespace llama_voice::dsp
