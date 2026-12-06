#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llama_voice::dsp {

// Blend an AI-denoised 16 kHz mono PCM16 track onto the raw microphone PCM16 track in STFT
// magnitude domain only (512-pt Hann window, 128-sample hop), preserving 100% raw mic phase.
// Avoids time-domain comb-filtering when neural voice isolators alter waveform phase.
std::vector<int16_t> phase_preserving_stft_blend(
    std::span<const int16_t> original,
    std::span<const int16_t> cleaned,
    float                    strength);

// Causal spectral-subtraction room-noise filter for 16 kHz mono PCM16 wake-word / speech streams.
// Uses half-overlapped 40 ms (640-sample) sqrt-Hann windows emitting 20 ms (320-sample) frames.
class RoomNoiseFilter {
public:
    static constexpr size_t kFrameSamples = 320;
    static constexpr size_t kWinSamples   = 640; // 2 * kFrameSamples
    static constexpr float  kDefaultNoise = 400.0f;

    RoomNoiseFilter();

    void reset();

    // Feed arbitrary-length 16 kHz mono PCM16; returns zero or more 320-sample filtered frames.
    std::vector<int16_t> process(std::span<const int16_t> pcm);

private:
    std::vector<float>   window_;
    std::vector<float>   noise_;
    std::vector<float>   frame_;
    std::vector<float>   tail_;
    bool                 has_tail_ = false;
    std::vector<int16_t> pending_;
};

} // namespace llama_voice::dsp
