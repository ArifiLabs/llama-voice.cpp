#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace llama_voice::dsp {

struct BeamformerConfig {
    int   channels         = 2;      // Number of microphone channels (2..8)
    int   sample_rate      = 16000;  // Audio sample rate (Hz)
    float mic_spacing_m    = 0.065f; // Linear inter-mic spacing or circular diameter (m; 65 mm default)
    bool  circular         = false;  // false = uniform linear array, true = uniform circular ring
    float target_angle_deg = 0.0f;   // Look direction in degrees (0 = broadside; [0..360) for circular)
    bool  auto_steer       = false;  // Continuously track active speaker via M-mic SRP-PHAT DOA
    float auto_steer_alpha = 0.28f;  // Circular EMA smoothing factor for auto-steer updates (0.05..1.0)
    float auto_steer_min_rms = 0.012f; // Minimum RMS energy required to update DOA / auto-steer
    bool  has_null_angle   = false;  // Enforce deterministic LCMV spatial null at null_angle_deg
    float null_angle_deg   = 0.0f;   // Fixed interferer azimuth (e.g. TV/fan) to null from frame 0
    bool  has_ignore_cone  = false;  // Angular ignore cone [ignore_min_deg, ignore_max_deg] (wrap-safe)
    float ignore_min_deg   = 0.0f;   // Start azimuth of ignored zone (degrees, normalized to [0..360))
    float ignore_max_deg   = 0.0f;   // End azimuth of ignored zone (degrees, normalized to [0..360))
    bool  enable_gsc       = true;   // Enable Adaptive Generalized Sidelobe Canceller (interferer nulling)
    float gsc_step_size    = 0.35f;  // Normalized frequency-domain LMS step size (0.05..0.6)
    float gsc_leakage      = 0.9995f; // Weight leakage for smooth tracking & low-frequency null depth
};

struct BeamformerStats {
    double suppression_db      = 0.0; // Output attenuation relative to raw ch0 (positive when cancelling off-axis interferer)
    double detected_doa_deg    = 0.0; // Estimated dominant azimuth angle (degrees: [-90..+90] linear, [0..360) circular)
    double active_steer_deg    = 0.0; // Current steered look angle (matches target_angle_deg or auto-steered angle)
    bool   doa_valid           = false;
    bool   doa_in_ignored_cone = false;
    int    blocks_processed    = 0;
    double total_ms            = 0.0;
    double audio_s             = 0.0;
};

// Pure C++20 Zero-VRAM Multi-Mic Acoustic Beamformer:
// Frequency-Domain Steered Delay-and-Sum / LCMV Fixed Interferer Nulling +
// M-Mic SRP-PHAT 360-deg DOA Auto-Steering + Griffiths-Jim Blocking Matrix +
// Adaptive GSC Interferer Canceller (>100x RT on 1 CPU core, 0 VRAM).
class MultiMicBeamformer {
public:
    explicit MultiMicBeamformer(BeamformerConfig cfg = {});
    ~MultiMicBeamformer();

    MultiMicBeamformer(const MultiMicBeamformer &) = delete;
    MultiMicBeamformer & operator=(const MultiMicBeamformer &) = delete;
    MultiMicBeamformer(MultiMicBeamformer &&) noexcept;
    MultiMicBeamformer & operator=(MultiMicBeamformer &&) noexcept;

    void reset();
    void set_target_angle_deg(float angle_deg);
    const BeamformerConfig & config() const noexcept;

    // Causal streaming processor: interleaved float32 [frames * channels] -> beamformed mono float32.
    std::vector<float> process_interleaved(std::span<const float> interleaved_f32);

    // Causal streaming PCM16 wrapper: interleaved int16 [frames * channels] -> beamformed mono int16.
    std::vector<int16_t> process_interleaved_pcm16(std::span<const int16_t> interleaved_pcm16);

    // Full-utterance offline beamformer (exact sample count preserved, flushes trailing overlap!).
    std::vector<float> process_offline(
        std::span<const float> interleaved_f32,
        BeamformerStats *      stats = nullptr);

    // Estimate dominant direction-of-arrival (DOA) in degrees [-90..+90] from a stereo/linear mic pair
    // using GCC-PHAT sub-sample lag interpolation.
    static float estimate_doa_deg(
        std::span<const float> ch0,
        std::span<const float> ch1,
        int                    sample_rate,
        float                  mic_spacing_m);

    // Estimate dominant DOA across all M channels (2..8) via broadband SRP-PHAT.
    // Returns [-90..+90] for linear arrays and [0..360) for circular arrays.
    static float estimate_doa_multimic_deg(
        std::span<const float> interleaved_f32,
        int                    channels,
        int                    sample_rate,
        float                  mic_spacing_m,
        bool                   circular,
        float *                confidence_out = nullptr);

    // Wrap any angle in degrees into [0, 360).
    static float normalize_angle_360(float deg) noexcept;

    // Signed shortest angular delta (to - from) in [-180, +180].
    static float shortest_angle_diff_deg(float from_deg, float to_deg) noexcept;

    // Wrap-safe check whether `angle_deg` lies inside the clockwise arc [min_deg, max_deg].
    // Handles wrap-around ranges like 345..15 or -15..15 cleanly.
    static bool angle_in_cone_deg(float angle_deg, float min_deg, float max_deg) noexcept;

    // Parse "min:max" or "min,max" angular range string (e.g. "20:50", "345:15", "-15:15").
    static bool parse_doa_range(std::string_view spec, float & min_deg, float & max_deg) noexcept;

    BeamformerStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice::dsp
