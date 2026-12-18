#pragma once

#include "llama_voice/agc.hpp"
#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/mmse_lsa.hpp"
#include "llama_voice/stft_blend.hpp"

#include <array>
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
    float       probability     = 0.0f;
    int64_t     timestamp_ms    = 0;
    int64_t     settle_delay_ms = 0; // Post-peak ms elapsed during rising-edge peak settling (audio_ms - timestamp_ms)
    bool        from_filtered   = false;
    bool        from_dpdfnet    = false;
    bool        is_nearmiss     = false;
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
    // Load one or more standalone custom classifier heads (e.g. ~200 KB "hey_atlas.gguf")
    // sharing the already-loaded mel + speech-embedding backbone (0 extra VRAM, ~0.03 ms/frame CPU).
    bool load_extra_classifiers(
        const std::string &        gguf_path,
        std::vector<std::string> * out_names = nullptr,
        std::string *              err       = nullptr);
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

    // Extract sequential 96-dim speech embeddings from 16 kHz mono PCM16 using the exact streaming
    // FeaturePipe (returns flattened [N_frames * 96] float32; used for custom KWS training & parity).
    std::vector<float> extract_embeddings_16k(std::span<const int16_t> pcm16) const;

    // Convenience offline clip scan (16 kHz mono PCM16): returns peak probability across all streaming windows.
    float scan_clip_peak(const std::string & model_name, std::span<const int16_t> pcm16, bool with_room_noise_filter = false) const;

    // Convenience offline clip scan with always-on neural DPDFNet dual-path (16 kHz mono PCM16).
    float scan_clip_peak_dpdfnet(
        const std::string &      model_name,
        std::span<const int16_t> pcm16,
        const DpdfNetModel *     dpdfnet_model,
        float                    dpdfnet_blend = 0.85f,
        bool                     keep_room_filter = false,
        bool                     enable_agc = true) const;

private:
    friend class WakeWordSession;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-client streaming wake-word session configuration.
struct WakeWordConfig {
    float threshold                     = 0.5f;
    float filtered_threshold            = 0.40f;
    int   trigger_level                 = 1;
    float refractory_seconds            = 2.0f;
    bool  enable_room_filter            = true;
    // Optional always-on neural DPDFNet denoised wake branch (0 VRAM, ~0.5-1.3% of 1 CPU core).
    // When non-null (and 16 kHz), runs an isolated per-session streaming DPDFNet branch in parallel
    // with the raw audio branch to rescue noisy/far-field wakes without touching the GPU.
    const DpdfNetModel * dpdfnet_model                 = nullptr;
    float                dpdfnet_threshold             = 0.40f;
    // Default 0.82 (~15 dB max attenuation floor): suppresses steady fan/HVAC/room noise
    // cleanly without crushing quiet far-field bedroom speech (-30..-38 dBFS) to -90 dBFS silence!
    float                dpdfnet_blend                 = 0.82f;
    bool                 keep_room_filter_with_dpdfnet = false;
    // Post-DPDFNet Speech-Gated AGC (0 VRAM, <0.02 ms/80ms): lifts quiet/far-field denoised
    // voices toward -18 dBFS without amplifying room silence. Override via GGML_ARIFI_WAKE_AGC=0|1.
    bool                 dpdfnet_agc                   = true;
    float                dpdfnet_agc_max_gain_db       = 15.0f;
    float                dpdfnet_agc_target_db         = -18.0f;
    float                dpdfnet_agc_min_speech_db     = -48.0f;
    float                dpdfnet_agc_speech_margin_db  = 8.0f;
    // 40 ms half-step staggered dual-phase scoring (0 extra DPDFNet runs, 0 VRAM, ~0.2 ms CPU/80ms):
    // eliminates the 80 ms openWakeWord frame-grid phase cliff on short bare "Jarvis" commands!
    // Kill-switch: GGML_ARIFI_WAKE_HALFSTEP=0|1.
    bool                 half_step_phase               = true;
    // Optional pure-physics Minimum-Statistics + Ephraim-Malah MMSE-LSA stationary noise pre-stage
    // before DPDFNet (0 VRAM, ~0.15% CPU, opt-in via --wake-mmse-pre or GGML_ARIFI_WAKE_MMSE_PRE=1;
    // off by default since DPDFNet8 achieves higher recall on natural raw spectra).
    bool                 dpdfnet_mmse_pre              = false;
    float                dpdfnet_mmse_max_atten_db     = -12.0f;
    // Rising-edge peak-settling: when a frame crosses threshold with prob < peak_settle_strong,
    // wait up to `peak_settle_max_frames` (80 ms each) while probability is still climbing so we
    // trigger on the true full-word peak (e.g. 0.98 instead of mid-word 0.31!) and hand the
    // complete unchopped wake phrase to Stage-2 WeSpeaker/STT. Strong hits (>= peak_settle_strong)
    // still fire immediately with 0 ms extra latency!
    float                peak_settle_strong            = 0.62f;
    int                  peak_settle_max_frames        = 5;
    // Speaker-agnostic soft-ear near-miss band: when > 0, local peaks in [nearmiss_threshold, eff_thresh)
    // emit `WakeWordDetection{is_nearmiss=true}` after settling so Stage-2 high-confidence STT can
    // rescue quiet/fast/accented wakes for any human speaker with zero speaker bias.
    float                nearmiss_threshold            = 0.0f;
    float                nearmiss_cooldown_s           = 1.5f;
};

// Per-client streaming wake-word session supporting one or more active wake words + optional RoomNoiseFilter / DPDFNet dual-path.
class WakeWordSession {
public:
    using Config = WakeWordConfig;

    WakeWordSession(const WakeWordEngine & engine, std::vector<std::string> model_names, Config cfg = {});

    void reset();

    // Feed 16 kHz mono PCM16 audio; returns any wake-word detections triggered in this chunk.
    std::vector<WakeWordDetection> process(std::span<const int16_t> pcm16, float dynamic_threshold_floor = 0.0f);

    // Clear refractory lockout for a model (used when Stage-2 rejects an early weak spike so a real wake immediately after is not blocked).
    void clear_refractory(const std::string & model_name);

    // Engage refractory lockout for a model (used when Stage-2 accepts a near-miss rescue so subsequent frames do not double-fire).
    void mark_triggered(const std::string & model_name);

    // Highest score seen on a given model since last reset.
    float peak_score(const std::string & model_name) const;

    // Copy the most recent up to max_samples 16 kHz mono PCM16 samples from the rolling raw buffer.
    std::vector<int16_t> recent_audio_16k(size_t max_samples = 40000) const;

    // Copy the most recent up to max_samples 16 kHz mono float32 samples from the always-on DPDFNet branch
    // (returns empty if DPDFNet branch is not active, allowing 0 ms zero-recompute Stage-2 verification!).
    std::vector<float> recent_dpdfnet_audio_16k(size_t max_samples = 40000) const;

    bool   has_dpdfnet_branch() const noexcept { return dpdf_state_ != nullptr; }
    size_t total_dpdf_samples() const noexcept { return total_dpdf_samples_; }

private:
    friend class WakeWordEngine;
    struct FeaturePipe {
        static constexpr size_t kMaxSamples   = 10 * 16000;
        static constexpr size_t kMaxMels      = 80; // Exact L1d-resident active window (72 history + 8 new -> 76-frame emb)
        static constexpr size_t kMelSamples   = 1760;
        static constexpr size_t kChunkSamples = 1280;
        static constexpr size_t kEmbFrames    = 76;
        static constexpr size_t kEmbStep      = 8;

        std::vector<float>    audio;
        size_t                audio_pos     = 0; // O(1) circular ring write cursor (zero 635 KB memmove per chunk)
        size_t                new_audio     = 0;
        std::vector<float>    mels;
        size_t                new_mels      = 0;
        int                   zero_chunks   = 0;
        int                   quiet_chunks  = 0;
        bool                  has_quiet_emb = false;
        std::array<float, 96> quiet_emb{};

        FeaturePipe();
        void reset(const WakeWordEngine & eng);
        void drain_audio(const WakeWordEngine & eng, std::vector<std::array<float, 96>> & out_embs);
        // Push PCM16 samples; emits zero or more 96-dim embeddings into `out_embs`.
        void push(const WakeWordEngine & eng, std::span<const int16_t> pcm16, std::vector<std::array<float, 96>> & out_embs);
        // Zero-copy normalized float32 [-1, 1] push (skips float->int16->float round-trip on DPDFNet branch).
        void push_f32(const WakeWordEngine & eng, std::span<const float> audio_f32, std::vector<std::array<float, 96>> & out_embs);
    };

    struct DetectorState {
        std::string        name;
        std::vector<float> embs_raw;    // [MAX_EMB * 96]
        size_t             new_raw = 0;
        int                trig_raw = 1;

        std::vector<float> embs_raw_h;  // [MAX_EMB * 96] (+40 ms half-step phase)
        size_t             new_raw_h = 0;
        int                trig_raw_h = 1;

        std::vector<float> embs_flt;    // [MAX_EMB * 96]
        size_t             new_flt = 0;
        int                trig_flt = 1;

        std::vector<float> embs_dpdf;   // [MAX_EMB * 96]
        size_t             new_dpdf = 0;
        int                trig_dpdf = 1;

        std::vector<float> embs_dpdf_h; // [MAX_EMB * 96] (+40 ms half-step phase)
        size_t             new_dpdf_h = 0;
        int                trig_dpdf_h = 1;

        int64_t            last_trig_ms = -1000000;
        int64_t            last_nm_ms   = -1000000;
        float              peak         = 0.0f;

        // Rising-edge peak settling state (tracks best peak across <= peak_settle_max_frames,
        // with 2-frame drop grace so lagged DPDFNet peaks catch up & trailing syllables aren't chopped!)
        bool               pending_hit          = false;
        float              pending_prob         = 0.0f;
        int64_t            pending_ts_ms        = 0;
        bool               pending_from_flt     = false;
        bool               pending_from_dpdf    = false;
        int                pending_frames_waited = 0;
        int                pending_drop_frames   = 0;

        // Soft-ear near-miss local peak tracker (never interferes with normal hits)
        bool               nm_pending           = false;
        float              nm_prob              = 0.0f;
        int64_t            nm_ts_ms             = 0;
        bool               nm_from_flt          = false;
        bool               nm_from_dpdf         = false;
        int                nm_frames_waited     = 0;
        int                nm_drop_frames       = 0;
    };

    const WakeWordEngine &     engine_;
    Config                     cfg_;
    FeaturePipe                pipe_raw_;
    FeaturePipe                pipe_raw_half_;
    FeaturePipe                pipe_flt_;
    FeaturePipe                pipe_dpdf_;
    FeaturePipe                pipe_dpdf_half_;
    bool                       half_step_active_ = true;
    dsp::RoomNoiseFilter                    room_filter_;
    DpdfNetModel::StatePtr                  dpdf_state_;
    std::unique_ptr<dsp::MmseLsaDenoiser>   dpdf_mmse_pre_;
    dsp::SpeechGatedAgc                     dpdf_agc_;
    bool                       dpdf_agc_active_ = false;
    std::vector<float>         dpdf_clean_ring_; // Pre-AGC linear DPDFNet output for Stage-2 STT/WeSpeaker/VAD
    size_t                     dpdf_clean_pos_  = 0;
    size_t                     total_dpdf_samples_ = 0;
    std::vector<DetectorState> detectors_;
    int64_t                    audio_ms_ = 0;
    size_t                     total_samples_ = 0;
};

} // namespace llama_voice
