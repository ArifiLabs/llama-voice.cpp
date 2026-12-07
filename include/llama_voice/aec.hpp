#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace llama_voice::dsp {

struct AecConfig {
    int   sample_rate   = 16000;
    int   tail_ms       = 160;   // Adaptive filter tail length (ms); rounded up to 16 ms partitions
    int   delay_ms      = 0;     // Known fixed playback-to-mic acoustic delay (ms)
    bool  auto_delay    = true;  // Automatically estimate bulk delay via GCC-PHAT when delay_ms == 0
    int   max_delay_ms  = 320;   // Maximum bulk delay search window (ms)
    float step_size     = 0.50f; // Normalized PBFDAF shadow filter step size (0.1..0.8)
    float leakage       = 0.9995f;
    bool  post_filter   = false; // Optional mild Wiener residual echo suppressor (off when feeding DPDFNet)
};

struct AecStats {
    double erle_db            = 0.0; // Echo Return Loss Enhancement (10*log10(E_mic / E_err))
    double detected_delay_ms  = 0.0;
    float  delay_confidence   = 0.0f;
    int    shadow_copies      = 0;
    int    shadow_resets      = 0;
    int    blocks_processed   = 0;
    double total_ms           = 0.0;
    double audio_s            = 0.0;
};

// Pure C++20 Partitioned-Block Frequency-Domain Adaptive Filter (PBFDAF / MDF)
// Acoustic Echo Canceller with Two-Path Shadow Filter double-talk protection
// and GCC-PHAT bulk delay estimation. Zero external dependencies, 0 VRAM, >100x RT on 1 CPU core.
class AcousticEchoCanceller {
public:
    explicit AcousticEchoCanceller(AecConfig cfg = {});
    ~AcousticEchoCanceller();

    AcousticEchoCanceller(const AcousticEchoCanceller &) = delete;
    AcousticEchoCanceller & operator=(const AcousticEchoCanceller &) = delete;
    AcousticEchoCanceller(AcousticEchoCanceller &&) noexcept;
    AcousticEchoCanceller & operator=(AcousticEchoCanceller &&) noexcept;

    void reset();
    void set_delay_samples(int delay_samples);
    int  delay_samples() const noexcept;
    const AecConfig & config() const noexcept;

    // Causal streaming block processor (16 kHz mono float32; mic & ref must be same length).
    // Returns echo-cancelled samples (exact same length as input, sample-aligned!).
    std::vector<float> process(std::span<const float> mic, std::span<const float> ref);

    // Convenience streaming PCM16 wrapper (16 kHz mono).
    std::vector<int16_t> process_pcm16(std::span<const int16_t> mic, std::span<const int16_t> ref);

    // Full-utterance offline echo cancellation (auto-estimates bulk delay via GCC-PHAT if enabled).
    std::vector<float> cancel_offline(
        std::span<const float> mic,
        std::span<const float> ref,
        int                    sample_rate = 16000,
        AecStats *             stats       = nullptr);

    AecStats stats() const noexcept;

    // Estimate bulk acoustic lag `d >= 0` (mic[n] ~= h * ref[n - d]) using GCC-PHAT.
    // Returns estimated lag in samples [0 .. max_delay_samples] and normalized confidence [0..1].
    static int estimate_delay_samples(
        std::span<const float> mic,
        std::span<const float> ref,
        int                    max_delay_samples,
        float *                out_confidence = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Thread-safe 16 kHz mono playback reference ring buffer for live single-PID server TTS tap.
// TTS engines push synthesized PCM (resampled 24 kHz -> 16 kHz) as audio is streamed out;
// Wyoming Wake / STT pull time-aligned reference chunks for live AEC barge-in!
class PlaybackRefRing {
public:
    explicit PlaybackRefRing(size_t capacity_samples = 16000 * 10);

    // Push mono float32 TTS audio at `sample_rate` (automatically resampled to 16 kHz).
    void push_audio(std::span<const float> audio, uint32_t sample_rate, int64_t now_ms);

    // Pop `n_samples` of 16 kHz reference audio for the active mic chunk (pads zeros if idle).
    void pop_reference(size_t n_samples, int64_t now_ms, std::vector<float> & out_ref);

    // True if non-silent reference playback is queued or finished within `hold_ms`.
    bool is_playing(int64_t now_ms, int64_t hold_ms = 600) const;

    void clear();

private:
    mutable std::mutex mu_;
    std::vector<float> ring_;
    size_t             head_         = 0; // read index
    size_t             tail_         = 0; // write index
    size_t             count_        = 0;
    int64_t            last_push_ms_ = 0;
};

} // namespace llama_voice::dsp
