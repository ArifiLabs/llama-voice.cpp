#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct NemotronDiarLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
};

struct NemotronDiarScoringConfig {
    int   sil_frames_per_spk   = 1;
    float pred_score_threshold = 0.25f;
    float scores_boost_latest  = 0.05f;
    float sil_threshold        = 0.20f;
    float strong_boost_rate    = 0.75f;
    float weak_boost_rate      = 1.50f;
    float min_pos_scores_rate  = 0.50f;
};

struct NemotronDiarConfig {
    std::string version             = "v3";
    int         d_model             = 512;
    int         n_layers            = 31;
    int         n_heads             = 8;
    int         d_ff                = 2048;
    int         subsampling_factor  = 8;
    int         feat_in             = 128;
    int         pos_emb_max_len     = 5000;
    float       rope_base           = 10000.0f;
    float       rotary_fraction     = 1.0f;
    bool        qkv_bias            = false;
    bool        pre_block_norm      = true;

    int         head_hidden_size    = 192;
    int         num_speakers        = 8;
    int         output_subsampling  = 1;
    int         upsample_factor     = 8;
    bool        high_resolution     = true;
    bool        learnable_silence   = true;
    bool        has_activity_head   = false;

    int         sample_rate         = 16000;
    float       window_size         = 0.025f;
    float       window_stride       = 0.010f;
    int         n_fft               = 512;
    int         n_mels              = 128;
    float       preemph             = 0.97f;
    float       log_zero_guard      = 5.9604645e-8f;

    NemotronDiarScoringConfig scoring;

    double seconds_per_output_frame() const noexcept {
        return static_cast<double>(window_stride) * static_cast<double>(output_subsampling);
    }
    int hop_length() const noexcept {
        return static_cast<int>(window_stride * static_cast<float>(sample_rate) + 0.5f);
    }
    int win_length() const noexcept {
        return static_cast<int>(window_size * static_cast<float>(sample_rate) + 0.5f);
    }
};

// Streaming geometry on the coarse 80 ms encoder frame grid.
struct NemotronDiarGeometry {
    int spkcache_len           = 264;
    int fifo_len               = 80;
    int chunk_len              = 13;
    int spkcache_update_period = 40;
    int chunk_left_context     = 0;
    int chunk_right_context    = 1;

    // Default V3 streaming: 1.04 s center chunk + 80 ms right context.
    static NemotronDiarGeometry streaming() noexcept { return {264, 80, 13, 40, 0, 1}; }
    // Low-latency V3 streaming: 0.32 s center chunk + 80 ms right context.
    static NemotronDiarGeometry low_latency() noexcept { return {264, 80, 4, 40, 0, 1}; }
    // High-accuracy chunked offline AOSC (for files longer than 6.6 min).
    static NemotronDiarGeometry offline() noexcept { return {264, 0, 264, 188, 1, 1}; }

    static NemotronDiarGeometry from_preset(const std::string & name);
    bool validate(int num_speakers, int sil_frames_per_spk, int pos_emb_max_len, std::string * err = nullptr) const;
};

// Pyannote/NeMo hysteresis binarization parameters.
struct NemotronDiarPostProcConfig {
    float  onset            = 0.641f;
    float  offset           = 0.561f;
    double pad_onset        = 0.229;
    double pad_offset       = 0.079;
    double min_duration_on  = 0.511;
    double min_duration_off = 0.296;
};

struct NemotronDiarSegment {
    double      start_s    = 0.0;
    double      end_s      = 0.0;
    int         speaker_id = 0;
    float       mean_prob  = 0.0f;
    std::string label; // Defaults to "SPEAKER_00", can be bridged to enrolled WeSpeaker identity.
};

struct NemotronDiarResult {
    int                n_frames                 = 0;     // Native 10 ms output frames
    int                num_speakers             = 8;
    double             sec_per_frame            = 0.01;
    std::vector<float> frame_probs;                      // [n_frames * num_speakers], frame-major
    std::vector<float> activity_probs;                   // Optional [n_frames * 3]: [sil, single, overlap]
    std::vector<NemotronDiarSegment> segments;

    int    detected_speakers       = 0;
    int    max_concurrent_speakers = 0;
    double speech_duration_s       = 0.0;
    double overlap_duration_s      = 0.0;
    double overlap_ratio           = 0.0;
    double audio_duration_s        = 0.0;
    double fe_ms                   = 0.0;
    double infer_ms                = 0.0;
    double total_ms                = 0.0;

    // Argmax speaker ID over [t0, t1] seconds (returns -1 if no frames or all below min_prob).
    int speaker_for_time(double t0, double t1, float min_prob = 0.0f) const noexcept;
    // Number of simultaneously active speakers at timestamp t (seconds).
    int active_speakers_at(double t, float thresh = 0.5f) const noexcept;

    std::string to_rttm(const std::string & file_id = "audio") const;
    std::string to_json() const;
    std::string to_srt() const;
};

struct NemotronDiarChunkOutput {
    std::vector<float> coarse_preds;   // [(state_frames + chunk_frames) * num_speakers]
    std::vector<float> native_preds;   // [(state_frames + chunk_frames) * upsample * num_speakers]
    std::vector<float> native_act;     // Optional [(state_frames + chunk_frames) * upsample * 3]
    std::vector<float> chunk_embs;     // [chunk_frames * d_model]
    int                total_frames        = 0;
    int                chunk_frames        = 0;
    int                native_total_frames = 0;
};

// Pure helper: hysteresis segmentation from frame probabilities (frame-major [n_frames, num_speakers]).
std::vector<NemotronDiarSegment> nemotron_diar_segments_from_probs(
    const float *                      probs,
    int64_t                            n_frames,
    int                                num_speakers,
    double                             sec_per_frame,
    const NemotronDiarPostProcConfig & cfg = {});

// Engine #18: Native C++20/ggml NVIDIA Nemotron-3-Diarization (Sortformer v3).
// 31-layer pre-LN RoPE Transformer + 8x feature stacking + 8x subpixel Conv1d
// upsampling for native 10 ms, 8-speaker overlapping diarization with streaming
// Arrival-Order Speaker Cache (AOSC) + FIFO. Loads official Nemotron-3-Diarization
// GGUF directly on Vulkan0 GPU or CPU (0 MiB VRAM).
class NemotronDiarizerModel {
public:
    NemotronDiarizerModel();
    ~NemotronDiarizerModel();

    NemotronDiarizerModel(const NemotronDiarizerModel &) = delete;
    NemotronDiarizerModel & operator=(const NemotronDiarizerModel &) = delete;
    NemotronDiarizerModel(NemotronDiarizerModel &&) noexcept;
    NemotronDiarizerModel & operator=(NemotronDiarizerModel &&) noexcept;

    bool load(const std::string & gguf_path, NemotronDiarLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const std::string &       backend_name() const noexcept;
    void *                    raw_backend() const noexcept;
    void                      set_shared_allocr(void * shared) noexcept;
    const NemotronDiarConfig & config() const noexcept;
    size_t                    weight_bytes() const noexcept;

    // Direct offline diarization (single full-attention pass when <= pos_emb_max_len,
    // automatically uses chunked offline AOSC for audio > 6.6 min).
    NemotronDiarResult diarize_offline(
        std::span<const float>             pcm_16k,
        const NemotronDiarPostProcConfig & pp = {});

    // Streaming AOSC diarization over a full audio buffer with the chosen latency geometry.
    NemotronDiarResult diarize_streaming(
        std::span<const float>             pcm_16k,
        const NemotronDiarGeometry &       geo = NemotronDiarGeometry::streaming(),
        const NemotronDiarPostProcConfig & pp  = {});

    // Low-level mel extraction and per-chunk neural forward (used by NemotronDiarStream).
    void extract_mel(
        const float *        audio,
        size_t               n_samples,
        std::vector<float> & out_mel,
        int &                out_frames,
        bool                 reflect_left) const;

    bool run_chunk(
        const float *             mel,
        int                       t_mel,
        const float *             spkcache,
        int                       spkcache_frames,
        const float *             fifo,
        int                       fifo_frames,
        NemotronDiarChunkOutput & out,
        std::string *             err = nullptr);

    const std::vector<float> & learnable_silence_embedding() const noexcept;
    int subsampled_len(int t_mel) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stateful streaming diarization session carrying incremental Mel + AOSC + FIFO state.
class NemotronDiarStream {
public:
    NemotronDiarStream(
        NemotronDiarizerModel &      model,
        const NemotronDiarGeometry & geo = NemotronDiarGeometry::streaming());
    ~NemotronDiarStream();

    NemotronDiarStream(const NemotronDiarStream &) = delete;
    NemotronDiarStream & operator=(const NemotronDiarStream &) = delete;

    void reset();
    // Feed 16 kHz mono float32 PCM samples; runs ready chunks incrementally.
    void feed_audio(std::span<const float> pcm_16k);
    // Flush trailing frames at end-of-stream using exact post-preemphasis zero padding.
    void finish();

    int64_t n_frames() const noexcept;
    double  seconds_per_frame() const noexcept;
    const std::vector<float> & frame_probs() const noexcept;
    const std::vector<float> & activity_probs() const noexcept;

    // Real-time room awareness helpers for wake shield / ChatterGate / realtime sessions.
    int   latest_active_speakers(float thresh = 0.5f) const noexcept;
    float recent_overlap_ratio(double window_s = 1.5, float thresh = 0.5f) const noexcept;
    int   speaker_for_time(double t0, double t1, float min_prob = 0.0f) const noexcept;

    NemotronDiarResult result(const NemotronDiarPostProcConfig & pp = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
