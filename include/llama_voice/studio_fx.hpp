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
    float warmth_hz          = 160.0f;
    float warmth_db          = 1.0f;         // Gentle low-shelf vocal warmth (0 = bypass)
    float eq_freq_hz         = 240.0f;
    float eq_q               = 1.2f;
    float eq_gain_db         = -1.0f;        // Clear low-mid boxiness
    float presence_hz        = 2600.0f;      // Optional peaking vocal clarity/presence (0 = bypass)
    float presence_q         = 1.1f;
    float presence_db        = 0.0f;
    float de_harsh_hz        = 6500.0f;
    float de_harsh_db        = -1.8f;        // Tame neural vocoder upper-harmonic buzz (0 = bypass)
    float comp_threshold_db  = 0.0f;         // Optional downward dynamics compressor (ratio <= 1.0 = bypass)
    float comp_ratio         = 1.0f;
    float comp_attack_ms     = 16.0f;
    float comp_release_ms    = 160.0f;
    float comp_makeup_db     = 0.0f;
    float limiter_ceiling    = 0.92f;
    float limiter_knee       = 0.80f;        // Fraction of ceiling where smooth tanh soft-knee begins
    float limiter_attack_ms  = 0.5f;
    float limiter_release_ms = 50.0f;

    // Broadcast narrator mastering preset (Atlas calmbaritone):
    // 75 Hz Butterworth HPF, -1.5 dB low-shelf @ 120 Hz, -1.5 dB Q=1.2 de-mud @ 260 Hz,
    // +1.4 dB Q=1.1 clarity lift @ 2.6 kHz, smooth 2:1 compressor (-18 dB, 16/160 ms, +3.5 dB makeup),
    // and smooth tanh soft-knee peak guard (0.92 ceiling).
    static StudioFxConfig broadcast_narrator(float sample_rate_hz = 48000.0f) noexcept {
        StudioFxConfig c;
        c.sample_rate_hz    = sample_rate_hz;
        c.highpass_hz       = 75.0f;
        c.highpass_q        = 0.70710678f;
        c.warmth_hz         = 120.0f;
        c.warmth_db         = -1.5f;
        c.eq_freq_hz        = 260.0f;
        c.eq_q              = 1.2f;
        c.eq_gain_db        = -1.5f;
        c.presence_hz       = 2600.0f;
        c.presence_q        = 1.1f;
        c.presence_db       = 1.4f;
        c.de_harsh_db       = 0.0f;
        c.comp_threshold_db = -18.0f;
        c.comp_ratio        = 2.0f;
        c.comp_attack_ms    = 16.0f;
        c.comp_release_ms   = 160.0f;
        c.comp_makeup_db    = 3.5f;
        c.limiter_ceiling   = 0.92f;
        c.limiter_knee      = 0.80f;
        return c;
    }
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

    // In-place mono float32 mastering (HPF + warmth + de-mud + de-harsh + smooth tanh soft-knee limiter).
    void process_inplace(std::span<float> samples) noexcept;

    // Smooth raised-cosine fade-in/fade-out on chunk edges to eliminate hard splice clicks/pops.
    static void apply_edge_fades(
        std::span<float> samples,
        float            sample_rate_hz,
        float            fade_in_ms  = 6.0f,
        float            fade_out_ms = 8.0f) noexcept;

    // Speech-preserving smooth raised-cosine fade-out for final utterance tails (especially
    // cinematic voice clones with room ambiance/reverb): detects where active vocal energy ends
    // so spoken words remain 100% untouched while 80-200 ms of room ambiance dissolves smoothly to 0.
    static void apply_smooth_tail_fade(
        std::span<float> samples,
        float            sample_rate_hz,
        float            fade_in_ms      = 6.0f,
        float            min_fade_out_ms = 80.0f,
        float            max_fade_out_ms = 200.0f) noexcept;

    // Trim excessive leading/trailing neural pad silence while preserving natural breath cushions.
    static void trim_edge_silence(
        std::vector<float> & samples,
        float                sample_rate_hz,
        float                thresh        = 0.006f,
        float                keep_lead_ms  = 30.0f,
        float                keep_trail_ms = 45.0f);

    // Compute peak-safe speech loudness makeup gain (active-frame RMS targeting ~-18.4 dBFS).
    static float compute_speech_gain(
        std::span<const float> samples,
        float                  target_rms    = 0.12f,
        float                  max_gain_db   = 7.5f,
        float                  min_gain_db   = -3.0f,
        float                  peak_headroom = 0.88f) noexcept;

    // Apply peak-safe speech loudness leveling in-place and return the applied linear gain.
    static float level_speech_rms(
        std::span<float> samples,
        float            target_rms    = 0.12f,
        float            max_gain_db   = 7.5f,
        float            min_gain_db   = -3.0f,
        float            peak_headroom = 0.88f) noexcept;

    // Join two float32 audio segments without "cut air" digital-zero cliffs:
    // - gap_ms <= 0: equal-power cosine overlap-crossfade of xfade_ms directly between tail and head.
    // - gap_ms > 0:  bridges with soft low-passed room-air matched to edge noise floor, crossfaded both sides.
    static void join_with_room_air(
        std::vector<float> &   dst,
        std::span<const float> src,
        float                  sample_rate_hz,
        float                  gap_ms   = 45.0f,
        float                  xfade_ms = 25.0f);

    // Convert processed/raw mono float32 [-1, 1] audio to little-endian PCM16.
    static void float_to_pcm16(std::span<const float> in, std::vector<int16_t> & out);

private:
    StudioFxConfig cfg_;
    BiquadState    hp_;
    BiquadState    warmth_;
    BiquadState    eq_;
    BiquadState    presence_;
    BiquadState    de_harsh_;
    bool           use_warmth_         = false;
    bool           use_presence_       = false;
    bool           use_de_harsh_       = false;
    bool           use_comp_           = false;
    float          comp_env_           = 0.0f;
    float          comp_attack_coeff_  = 0.0f;
    float          comp_release_coeff_ = 0.0f;
    float          comp_thresh_lin_    = 1.0f;
    float          comp_slope_         = 0.0f;
    float          comp_makeup_lin_    = 1.0f;
    float          env_                = 0.0f;
    float          attack_coeff_       = 0.0f;
    float          release_coeff_      = 0.0f;
};

} // namespace llama_voice::dsp
