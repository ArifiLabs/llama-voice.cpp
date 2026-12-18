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
    int   max_delay_ms  = 1000;  // Maximum bulk delay search window (ms; covers wired + Bluetooth + HA buffer)
    float step_size     = 0.50f; // Normalized PBFDAF shadow filter step size (0.1..0.8)
    float leakage       = 0.9995f;
    bool  post_filter   = false; // Optional mild Wiener residual echo suppressor (off when feeding DPDFNet)
};

struct AecStats {
    double erle_db            = 0.0; // Cumulative Echo Return Loss Enhancement (10*log10(E_mic / E_err))
    double erle_recent_db     = 0.0; // Recent smoothed ERLE (dB) over active far-end playback
    double detected_delay_ms  = 0.0;
    float  delay_confidence   = 0.0f;
    int    delay_updates      = 0;
    bool   delay_locked       = false;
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
    static constexpr uint64_t kCursorAuto = ~uint64_t{0};

    explicit PlaybackRefRing(size_t capacity_samples = 16000 * 20);

    // Push mono float32 TTS audio at `sample_rate` (automatically resampled to 16 kHz).
    void push_audio(std::span<const float> audio, uint32_t sample_rate, int64_t now_ms);

    // Push continuous 1.0x real-time host speaker loopback/monitor reference audio (e.g. PipeWire/Pulse
    // monitor or FIFO pipe). Tracks audible energy independently so digital silence never holds
    // `is_playing()` true, and prevents cumulative clock-drift lag across 24/7 operation.
    void push_live_reference(std::span<const float> audio, uint32_t sample_rate, int64_t now_ms);
    void push_live_reference_pcm16(std::span<const int16_t> pcm, uint32_t sample_rate, int64_t now_ms);
    void mark_live_disconnected();

    // Multi-consumer broadcast read: each session tracks its own monotonic `cursor` so concurrent
    // Wyoming Wake, Wyoming STT, and /v1/realtime sessions all receive identical reference audio!
    // Pass `cursor = kCursorAuto` on first read to snap automatically to the live playback position.
    void read_reference(uint64_t & cursor, size_t n_samples, int64_t now_ms, std::vector<float> & out_ref) const;

    // Backwards-compatible single-consumer pop wrapper (uses internal cursor).
    void pop_reference(size_t n_samples, int64_t now_ms, std::vector<float> & out_ref);

    // True if non-silent reference playback is queued/audible or finished within `hold_ms`.
    bool is_playing(int64_t now_ms, int64_t hold_ms = 1200) const;

    // Live host loopback telemetry (for /v1/aec/status and duplicate TTS-tap arbitration).
    bool     is_live_connected(int64_t now_ms, int64_t timeout_ms = 2500) const;
    bool     is_live_active(int64_t now_ms, int64_t hold_ms = 1200) const;
    float    live_rms_db() const;
    uint64_t total_live_samples() const;

    // Real-time millisecond timestamp when current/last TTS audio finishes playing out of the speaker (0 if none).
    int64_t playback_end_ms() const;

    void clear();

private:
    mutable std::mutex mu_;
    std::vector<float> ring_;
    uint64_t           total_written_      = 0;
    uint64_t           burst_start_sample_ = 0;
    int64_t            burst_start_ms_     = 0;
    uint64_t           legacy_cursor_      = 0;
    int64_t            last_push_ms_       = 0;
    int64_t            playback_end_ms_    = 0;
    // Live host loopback state (continuous 1x RT stream)
    bool               live_connected_     = false;
    int64_t            live_last_rx_ms_    = 0;
    int64_t            live_active_ms_     = 0;
    float              live_rms_db_        = -120.0f;
    uint64_t           total_live_samples_ = 0;
};

} // namespace llama_voice::dsp
