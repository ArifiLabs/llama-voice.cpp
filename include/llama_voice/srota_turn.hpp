#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct SrotaTurnLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
};

struct SrotaTurnConfig {
    uint32_t sample_rate             = 16000;
    float    fps                     = 12.5f;   // 80 ms per frame (1280 samples @ 16 kHz)
    uint32_t num_mel_bins            = 128;
    uint32_t enc_d_model             = 896;
    uint32_t enc_layers              = 18;
    uint32_t enc_heads               = 14;
    uint32_t enc_ffn_dim             = 3584;
    uint32_t enc_downsample_dim      = 480;
    uint32_t enc_output_dim          = 1024;
    uint32_t enc_frames_per_chunk    = 13;
    uint32_t enc_left_context_frames = 104;
    uint32_t fus_d_model             = 512;
    uint32_t fus_layers              = 4;
    uint32_t fus_heads               = 8;
    uint32_t fus_ffn_dim             = 2048;
    float    fus_left_context_s      = 20.0f;
};

struct SrotaTurnResult {
    int                n_frames = 0;       // 12.5 Hz (80 ms/frame)
    float              fps      = 12.5f;
    std::vector<float> user_eot;           // [n_frames] P(user turn ending)
    std::vector<float> user_int;           // [n_frames] P(user real interruption vs backchannel)
    std::vector<float> agent_eot;          // [n_frames] P(agent turn ending)
    std::vector<float> agent_int;          // [n_frames] P(agent interruption)
    double             mel_ms      = 0.0;
    double             encode_ms   = 0.0;
    double             fuse_ms     = 0.0;
    double             total_ms    = 0.0;
    bool               used_va_hint = false;

    float latest_user_eot() const noexcept { return user_eot.empty() ? 0.0f : user_eot.back(); }
    float latest_user_int() const noexcept { return user_int.empty() ? 0.0f : user_int.back(); }
};

// Engine #16: Native C++20/ggml causal stereo full-duplex turn-taking model
// (Apache-2.0 Suraj527/srota-turn: causal Qwen3-ASR-0.6B audio encoder +
// 4-layer causal two-channel RoPE fusion transformer).
//
// Evaluates stereo audio (channel 0 = user mic, channel 1 = agent TTS playback)
// or fast single-encoder mode (channel 0 = user mic, channel 1 = 50 Hz agent
// speaking-state VA hint, cutting encoder compute in half) at 80 ms frames.
class SrotaTurnModel {
public:
    SrotaTurnModel();
    ~SrotaTurnModel();

    SrotaTurnModel(const SrotaTurnModel &) = delete;
    SrotaTurnModel & operator=(const SrotaTurnModel &) = delete;
    SrotaTurnModel(SrotaTurnModel &&) noexcept;
    SrotaTurnModel & operator=(SrotaTurnModel &&) noexcept;

    bool load(const std::string & gguf_path, SrotaTurnLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const std::string & backend_name() const noexcept;
    void *              raw_backend() const noexcept;
    void                set_shared_allocr(void * shared) noexcept;

    const SrotaTurnConfig & config() const noexcept;
    size_t weight_bytes() const noexcept;

    // Full two-channel stereo inference: user_pcm_16k (ch0) + agent_pcm_16k (ch1).
    // Empty agent_pcm_16k is treated as silence.
    SrotaTurnResult infer_stereo(
        std::span<const float> user_pcm_16k,
        std::span<const float> agent_pcm_16k = {});

    // Fast agent-VA-hint inference (2x faster encoder): runs the 18-layer encoder on
    // user_pcm_16k only and replaces channel 1 with the trained VA hint embedding
    // from 50 Hz agent speaking flags (0.0f or 1.0f per 20 ms frame).
    SrotaTurnResult infer_with_agent_va(
        std::span<const float> user_pcm_16k,
        std::span<const float> agent_va_50hz);

    // Opaque per-stream incremental Mel + completed-chunk K/V cache (owned by SrotaTurnStream).
    struct StreamCache;
    std::shared_ptr<StreamCache> create_stream_cache() const;
    SrotaTurnResult infer_streaming_step(
        StreamCache &          cache,
        std::span<const float> user_pcm_16k,
        std::span<const float> agent_pcm_16k,
        std::span<const float> agent_va_50hz,
        bool                   use_va_hint);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stateful rolling-window streaming wrapper around SrotaTurnModel for live 80 ms duplex loops.
class SrotaTurnStream {
public:
    explicit SrotaTurnStream(double max_window_s = 8.32) noexcept
        : max_samples_(static_cast<size_t>(max_window_s * 16000.0)) {}

    void reset() {
        user_ring_.clear();
        agent_ring_.clear();
        agent_va_50hz_.clear();
        stream_cache_.reset();
        last_eot_ = 0.0f;
        last_int_ = 0.0f;
        total_evals_ = 0;
    }

    // Push synchronized 16 kHz user & optional agent audio (or agent_speaking flag).
    void push_audio(std::span<const float> user_16k,
                    std::span<const float> agent_16k = {},
                    bool                   agent_speaking = false) {
        user_ring_.insert(user_ring_.end(), user_16k.begin(), user_16k.end());
        if (!agent_16k.empty()) {
            agent_ring_.insert(agent_ring_.end(), agent_16k.begin(), agent_16k.end());
            while (agent_ring_.size() < user_ring_.size()) agent_ring_.push_back(0.0f);
        } else {
            agent_ring_.resize(user_ring_.size(), 0.0f);
        }
        const size_t need_va = user_ring_.size() / 320u;
        while (agent_va_50hz_.size() < need_va) {
            agent_va_50hz_.push_back(agent_speaking ? 1.0f : 0.0f);
        }
        // Keep window chunk-aligned to 13 frames (1.04 s = 16640 samples) so causal conv positions match.
        constexpr size_t kChunkSamples = 16640u;
        if (user_ring_.size() > max_samples_ + kChunkSamples) {
            const size_t drop_chunks = (user_ring_.size() - max_samples_) / kChunkSamples;
            const size_t drop_samp   = drop_chunks * kChunkSamples;
            user_ring_.erase(user_ring_.begin(), user_ring_.begin() + static_cast<ptrdiff_t>(drop_samp));
            if (agent_ring_.size() >= drop_samp) {
                agent_ring_.erase(agent_ring_.begin(), agent_ring_.begin() + static_cast<ptrdiff_t>(drop_samp));
            }
            const size_t drop_va = drop_samp / 320u;
            if (agent_va_50hz_.size() >= drop_va) {
                agent_va_50hz_.erase(agent_va_50hz_.begin(), agent_va_50hz_.begin() + static_cast<ptrdiff_t>(drop_va));
            }
            // Ring shifted left: invalidate incremental cache so next evaluate re-seeds cleanly
            stream_cache_.reset();
        }
    }

    bool ready() const noexcept { return user_ring_.size() >= 1280u; }

    // Evaluate latest 80 ms frame (uses fast VA-hint mode if prefer_va_hint=true and no real agent PCM).
    // Uses exact incremental Mel + completed-chunk K/V cache when available (kill-switch: GGML_ARIFI_SROTA_STREAM_CACHE=0).
    SrotaTurnResult evaluate(SrotaTurnModel & model, bool prefer_va_hint = true) {
        if (!model.is_loaded() || !ready()) return {};
        if (!stream_cache_) {
            stream_cache_ = model.create_stream_cache();
        }
        SrotaTurnResult res = stream_cache_
            ? model.infer_streaming_step(*stream_cache_, user_ring_, agent_ring_, agent_va_50hz_, prefer_va_hint)
            : (prefer_va_hint
                   ? model.infer_with_agent_va(user_ring_, agent_va_50hz_)
                   : model.infer_stereo(user_ring_, agent_ring_));
        if (res.n_frames > 0) {
            last_eot_ = res.latest_user_eot();
            last_int_ = res.latest_user_int();
            ++total_evals_;
        }
        return res;
    }

    float    last_user_eot() const noexcept { return last_eot_; }
    float    last_user_int() const noexcept { return last_int_; }
    uint64_t eval_count()    const noexcept { return total_evals_; }

private:
    size_t             max_samples_ = 133120; // 8.32 s = 8 chunks of 1.04 s
    std::vector<float> user_ring_;
    std::vector<float> agent_ring_;
    std::vector<float> agent_va_50hz_;
    std::shared_ptr<SrotaTurnModel::StreamCache> stream_cache_;
    float              last_eot_ = 0.0f;
    float              last_int_ = 0.0f;
    uint64_t           total_evals_ = 0;
};

} // namespace llama_voice
