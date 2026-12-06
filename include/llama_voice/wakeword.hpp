#pragma once

#include "llama_voice/stft_blend.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct WakeWordModelInfo {
    std::string name;
    std::string phrase;
    int         in_dim        = 1536;
    int         hidden        = 128;
    bool        has_ln        = true;
    bool        has_stage2    = false;
    int         stage2_hidden = 64;
    float       stage2_thresh = 0.5f;
};

struct WakeWordDetection {
    std::string model;
    float       probability = 0.0f;
    int64_t     timestamp_ms = 0;
    bool        from_filtered = false;
};

// Pure C++20 openWakeWord engine loaded from ONE self-contained GGUF bundle (zero Python, zero TFLite, 0 VRAM).
class WakeWordEngine {
public:
    WakeWordEngine();
    ~WakeWordEngine();

    WakeWordEngine(const WakeWordEngine &) = delete;
    WakeWordEngine & operator=(const WakeWordEngine &) = delete;
    WakeWordEngine(WakeWordEngine &&) noexcept;
    WakeWordEngine & operator=(WakeWordEngine &&) noexcept;

    bool load(const std::string & gguf_path, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const std::vector<WakeWordModelInfo> & models() const noexcept;
    bool has_model(const std::string & name) const noexcept;

    // Low-level parity API:
    //   compute_mels: 1760 float32 raw int16-scale samples -> 8 * 32 = 256 transformed mel values
    //   compute_embedding: 76 * 32 mel patch -> 96-dim speech embedding
    //   classify: 16 * 96 embeddings -> probability in [0, 1]
    void  compute_mels_1760(const float * samples_1760, float * out_8x32) const;
    void  compute_embedding(const float * mel_76x32, float * out_96) const;
    float classify(const std::string & model_name, const float * emb_16x96) const;

    // Convenience offline clip scan (16 kHz mono PCM16): returns peak probability across all streaming windows.
    float scan_clip_peak(const std::string & model_name, std::span<const int16_t> pcm16, bool with_room_noise_filter = false) const;

private:
    friend class WakeWordSession;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-client streaming wake-word session configuration.
struct WakeWordConfig {
    float threshold            = 0.5f;
    float filtered_threshold   = 0.40f;
    int   trigger_level        = 1;
    float refractory_seconds   = 2.0f;
    bool  enable_room_filter   = true;
};

// Per-client streaming wake-word session supporting one or more active wake words + optional RoomNoiseFilter dual-path.
class WakeWordSession {
public:
    using Config = WakeWordConfig;

    WakeWordSession(const WakeWordEngine & engine, std::vector<std::string> model_names, Config cfg = {});

    void reset();

    // Feed 16 kHz mono PCM16 audio; returns any wake-word detections triggered in this chunk.
    std::vector<WakeWordDetection> process(std::span<const int16_t> pcm16, float dynamic_threshold_floor = 0.0f);

    // Highest score seen on a given model since last reset.
    float peak_score(const std::string & model_name) const;

    // Copy the most recent up to max_samples 16 kHz mono PCM16 samples from the rolling buffer.
    std::vector<int16_t> recent_audio_16k(size_t max_samples = 40000) const;

private:
    struct FeaturePipe {
        static constexpr size_t kMaxSamples   = 10 * 16000;
        static constexpr size_t kMaxMels      = 10 * 97;
        static constexpr size_t kMelSamples   = 1760;
        static constexpr size_t kChunkSamples = 1280;
        static constexpr size_t kEmbFrames    = 76;
        static constexpr size_t kEmbStep      = 8;

        std::vector<float> audio;
        size_t             new_audio = 0;
        std::vector<float> mels;
        size_t             new_mels  = 0;

        FeaturePipe();
        void reset(const WakeWordEngine & eng);
        // Push PCM16 samples; emits zero or more 96-dim embeddings into `out_embs`.
        void push(const WakeWordEngine & eng, std::span<const int16_t> pcm16, std::vector<std::vector<float>> & out_embs);
    };

    struct DetectorState {
        std::string        name;
        std::vector<float> embs_raw;    // [MAX_EMB * 96]
        size_t             new_raw = 0;
        int                trig_raw = 1;

        std::vector<float> embs_flt;    // [MAX_EMB * 96]
        size_t             new_flt = 0;
        int                trig_flt = 1;

        int64_t            last_trig_ms = -1000000;
        float              peak         = 0.0f;
    };

    const WakeWordEngine &     engine_;
    Config                     cfg_;
    FeaturePipe                pipe_raw_;
    FeaturePipe                pipe_flt_;
    dsp::RoomNoiseFilter       room_filter_;
    std::vector<DetectorState> detectors_;
    int64_t                    audio_ms_ = 0;
    size_t                     total_samples_ = 0;
};

} // namespace llama_voice
