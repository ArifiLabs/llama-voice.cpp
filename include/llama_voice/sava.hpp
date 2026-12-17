#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llama_voice {

// -----------------------------------------------------------------------------
// Engine #24: Native C++20 Inworld SAVA (Semantic Acoustic Voice Activity)
//
// Apache-2.0 streaming speech activity (VAD) and 4-horizon end-of-turn (EOT)
// detector in one 25.5M-parameter (~26.4 MiB Q8_0, 0 MiB VRAM) model.
//
// Input:  16 kHz mono float32 PCM in [-1, 1], framed every 40 ms (640 samples).
// Output: per 40 ms frame:
//   - speech_ontime: P(speech at frame t), 0 ms lookahead
//   - speech:        P(speech at frame t - lookahead_frames), 120 ms lookahead
//   - turn:          P(turn ended by frame t) (horizon 0)
//   - turn_horizons: all 4 horizons (0, 200, 400, 800 ms) for eager vs confirmed EOT
//
// Thread safety: SavaModel weights are immutable after load(). Multiple threads
// may step independent SavaState instances concurrently with zero locking.
// -----------------------------------------------------------------------------

struct SavaAttnConfig {
    int   num_heads      = 8;
    int   num_kv_heads   = 2;
    int   head_dim       = 64;
    int   sliding_window = 512;
    float rope_theta     = 10000.0f;
    bool  xsa            = true;
    float xsa_alpha      = 1.0f;
};

struct SavaMambaConfig {
    int expand      = 2;
    int head_dim    = 64;
    int state_size  = 128;
    int num_groups  = 1;
    int conv_kernel = 4;
};

struct SavaConfig {
    int   sample_rate          = 16000;
    int   frame_samples        = 640;   // 40 ms @ 16 kHz
    int   mel_bins             = 128;
    int   mel_fft              = 400;   // 25 ms
    int   mel_hop              = 160;   // 10 ms (4 hops per 40 ms frame)
    int   hidden_size          = 512;
    int   ffn_size             = 2048;
    float rms_eps              = 1e-6f;
    int   vad_hidden_size      = 512;
    int   vad_ffn_size         = 1536;
    int   turn_hidden_size     = 512;
    int   turn_ffn_size        = 1536;
    int   vad_embed_size       = 64;
    int   lookahead_frames     = 3;     // 120 ms
    int   mixer_context_frames = 2;
    float log_energy_floor     = 1e-5f;

    std::vector<std::string> layers        = {"mamba", "mamba", "mamba", "attention"};
    std::vector<int>         turn_horizons = {0, 5, 10, 20}; // in 40 ms frames (0, 200, 400, 800 ms)

    SavaMambaConfig mamba;
    SavaAttnConfig  trunk_attn;
    SavaAttnConfig  vad_attn;
    SavaAttnConfig  turn_attn;
};

struct SavaFrameOut {
    int64_t              frame_index   = 0;     // 0-based emitted frame index
    int64_t              judged_frame  = 0;     // frame_index - lookahead_frames
    float                speech_ontime = 0.0f;  // P(speech) on time (0 ms lag)
    float                speech        = 0.0f;  // P(speech) lookahead verdict (120 ms lag)
    float                turn          = 0.0f;  // P(turn ended) at horizon 0
    std::array<float, 4> turn_horizons = {0.0f, 0.0f, 0.0f, 0.0f}; // 0, 200, 400, 800 ms
};

struct SavaPolicy {
    float speech_threshold            = 0.5f;
    float turn_threshold              = 0.9f;
    int   pre_roll_ms                 = 800;
    int   min_silence_before_check_ms = 0;
    int   max_silence_ms              = 1600;
    int   min_speech_ms               = 400;
    int   min_confident_speech_ms     = 200;
    float confident_speech_threshold  = 0.9f;
};

struct SavaTurn {
    int64_t     start_frame = 0;      // inclusive (with pre-roll)
    int64_t     end_frame   = 0;      // exclusive
    int         speech_ms   = 0;
    std::string reason;               // "turn", "silence", or "end"
    bool        kept        = false;

    double start_seconds() const noexcept { return static_cast<double>(start_frame) * 0.04; }
    double end_seconds()   const noexcept { return static_cast<double>(end_frame) * 0.04; }
};

class SavaTurnSegmenter {
public:
    explicit SavaTurnSegmenter(SavaPolicy policy = {}, int lookahead_frames = 3);

    void reset();
    bool is_open() const noexcept { return has_open_; }

    // Feed a single emitted SavaFrameOut; returns closed turn if this frame closed one.
    bool feed(const SavaFrameOut & fr, SavaTurn & out_turn);

    // Close any open turn at stream end.
    bool finish(SavaTurn & out_turn);

private:
    SavaPolicy policy_;
    int        lag_          = 3;
    bool       has_open_     = false;
    int64_t    start_frame_  = 0;
    int64_t    last_judged_  = -1;
    int        speech_ms_    = 0;
    int        confident_ms_ = 0;
    int        pause_frames_ = 0;

    SavaTurn close_turn(int64_t end_frame, const char * reason);
};

struct SavaClipResult {
    // Frame-aligned curves of length T = ceil(n_samples / 640):
    // speech[t] is the lookahead verdict judging frame t;
    // speech_ontime[t] is the 0 ms verdict; turn[t] is horizon-0 EOT at frame t.
    std::vector<float>                speech;
    std::vector<float>                speech_ontime;
    std::vector<float>                turn;
    std::vector<std::array<float, 4>> turn_horizons;
    std::vector<SavaTurn>             turns;
    double                            audio_sec = 0.0;
    double                            total_ms  = 0.0;
    double                            rtf       = 0.0; // audio_sec / (total_ms / 1000)
};

// Opaque per-stream state (constant memory ~1.6 MiB, zero allocations per frame).
struct SavaState {
    struct Impl;
    std::unique_ptr<Impl> impl;

    SavaState();
    ~SavaState();
    SavaState(SavaState &&) noexcept;
    SavaState & operator=(SavaState &&) noexcept;
    SavaState(const SavaState &) = delete;
    SavaState & operator=(const SavaState &) = delete;

    int64_t frames() const noexcept;
    bool    closed() const noexcept;
};

class SavaModel {
public:
    SavaModel();
    ~SavaModel();
    SavaModel(SavaModel &&) noexcept;
    SavaModel & operator=(SavaModel &&) noexcept;
    SavaModel(const SavaModel &) = delete;
    SavaModel & operator=(const SavaModel &) = delete;

    // Load converted SAVA GGUF (Q8_0, F16, or F32). Runs strictly on CPU (0 MiB VRAM).
    bool load(const std::string & gguf_path, int n_threads = 1);
    void unload();

    bool               is_loaded()    const noexcept;
    const SavaConfig & config()       const noexcept;
    std::string        backend_name() const;
    size_t             weight_bytes() const noexcept;

    // Create / reset an independent streaming state.
    SavaState create_state() const;
    void      reset_state(SavaState & st) const;

    // Step one exact 640-sample (40 ms @ 16 kHz) frame with zero heap allocations.
    SavaFrameOut step_frame(const float * pcm_640, SavaState & st) const;

    // Append arbitrary-length 16 kHz mono float32 PCM; steps every complete 40 ms frame.
    std::vector<SavaFrameOut> push_samples(const float * pcm, size_t n_samples, SavaState & st) const;

    // Pad partial tail frame + step `lookahead_frames` silent frames to drain final verdicts.
    std::vector<SavaFrameOut> flush(SavaState & st) const;

    // Convenience full-clip analysis returning frame-aligned curves + segmented turns.
    SavaClipResult analyze(const float * pcm, size_t n_samples, const SavaPolicy & policy = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
