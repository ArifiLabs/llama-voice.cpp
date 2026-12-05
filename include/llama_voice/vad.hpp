#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace llama_voice::dsp {

// High-quality windowed-sinc mono resampler (24k/48k <-> 16k, zero external deps).
std::vector<float> resample_sinc(std::span<const float> in, uint32_t src_rate, uint32_t dst_rate, int half_taps = 16);

struct VadConfig {
    uint32_t sample_rate_hz      = 16000;
    uint32_t frame_ms            = 20;     // 320 samples @ 16 kHz
    float    energy_thresh_dbfs  = -42.0f; // minimum RMS energy to count as speech
    float    noise_floor_margin  = 9.0f;   // dB above adaptive noise floor
    uint32_t min_speech_frames   = 4;      // 80 ms speech onset
    uint32_t min_silence_frames  = 25;     // 500 ms end-of-utterance hangover
};

struct VadSegment {
    size_t start_sample = 0;
    size_t end_sample   = 0;
};

// Lightweight streaming Voice Activity Detector (adaptive energy + zero-crossing gate).
class VoiceActivityDetector {
public:
    explicit VoiceActivityDetector(VadConfig cfg = {});

    void reset() noexcept;

    // Process one frame (size == frame_samples()). Returns true if currently in speech.
    bool process_frame(std::span<const float> frame) noexcept;

    // Detect all speech segments in a full mono audio buffer.
    std::vector<VadSegment> detect_segments(std::span<const float> audio);

    size_t frame_samples() const noexcept {
        return static_cast<size_t>(cfg_.sample_rate_hz) * cfg_.frame_ms / 1000;
    }

private:
    VadConfig cfg_;
    float     noise_floor_db_ = -60.0f;
    bool      in_speech_      = false;
    uint32_t  speech_run_     = 0;
    uint32_t  silence_run_    = 0;
};

} // namespace llama_voice::dsp
