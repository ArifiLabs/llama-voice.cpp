#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace llama_voice::dsp {

struct DereverbConfig {
    int   sample_rate       = 16000;  // Audio sample rate in Hz (8000..48000; tuned for 16 kHz)
    int   fft_size          = 512;    // STFT window size (power of 2; 32 ms @ 16 kHz)
    int   hop_size          = 128;    // STFT hop size (8 ms @ 16 kHz -> 75% WOLA overlap)
    int   prediction_delay  = 3;      // Delay Delta in STFT frames (24 ms: preserves direct speech + early reflections)
    int   filter_taps       = 10;     // Online RLS-WPE taps K (80 ms span: 24..104 ms late reflections)
    float forgetting_factor = 0.990f; // RLS exponential forgetting factor alpha (0.95..0.999)
    float strength          = 0.85f;  // Wet dereverberation blend [0.0 = bypass, 1.0 = full dereverb]
    float late_suppress     = 0.45f;  // Causal Lebart late-tail (>100 ms) Wiener strength [0.0..0.85]
    float estimated_rt60_s  = 0.55f;  // Nominal room RT60 (seconds) for late-tail decay model (0.2..1.5 s)
    float min_gain_db       = -14.0f; // Floor for late-tail spectral gain (prevents musical noise / speech dropouts)
};

struct DereverbStats {
    double late_tail_suppression_db = 0.0; // Mean late-reverb suppression reported across processed frames
    double avg_gain_db              = 0.0; // Mean post-filter gain in dB
    int    frames_processed         = 0;
    double total_ms                 = 0.0;
    double audio_s                  = 0.0;
};

// Pure C++20 Zero-VRAM Causal Online Dereverberator:
// Combines STFT-domain Online RLS Weighted Prediction Error (WPE, Yoshioka & Nakatani)
// with a causal Lebart spectral late-reverb tail suppressor. Strips smeared 24..800 ms
// far-field room reflections while keeping dry near-field speech & consonant attacks
// intact (>100x RT on 1 CPU core, ~250 KB RAM, 0 VRAM).
class OnlineDereverberator {
public:
    explicit OnlineDereverberator(DereverbConfig cfg = {});
    ~OnlineDereverberator();

    OnlineDereverberator(const OnlineDereverberator &) = delete;
    OnlineDereverberator & operator=(const OnlineDereverberator &) = delete;
    OnlineDereverberator(OnlineDereverberator &&) noexcept;
    OnlineDereverberator & operator=(OnlineDereverberator &&) noexcept;

    void reset();
    const DereverbConfig & config() const noexcept;

    // Causal streaming float32 processor: appends input and emits ready dereverberated samples.
    std::vector<float> process(std::span<const float> audio_f32);

    // Causal streaming PCM16 wrapper (16-bit signed mono).
    std::vector<int16_t> process_pcm16(std::span<const int16_t> audio_pcm16);

    // Flush trailing WOLA overlap samples at end of stream (and reset internal state).
    std::vector<float> flush();

    // Full-utterance offline dereverberation (exact sample count preserved, group delay compensated).
    std::vector<float> process_offline(
        std::span<const float> audio_f32,
        DereverbStats *        stats = nullptr);

    DereverbStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice::dsp
