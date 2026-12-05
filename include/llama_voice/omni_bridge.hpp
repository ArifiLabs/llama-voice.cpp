#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct OmniAudioConfig {
    uint32_t sample_rate      = 16000;
    uint32_t n_fft            = 400;
    uint32_t win_len          = 400;
    uint32_t hop_len          = 160;
    uint32_t n_mel_bins       = 128;
    uint32_t n_layers         = 17;
    uint32_t d_model          = 768;
    uint32_t d_ffn            = 1792;
    uint32_t n_heads          = 8;
    uint32_t n_heads_kv       = 4;
    uint32_t proj_dim         = 2048;
    uint32_t attn_window_size = 32;
    float    norm_eps         = 1e-5f;
    float    rope_theta       = 1000000.0f;
    std::string projector_type = "lfm3a";
};

struct OmniLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
};

struct OmniEncodeResult {
    std::vector<float> embeddings;  // [n_tokens, proj_dim] row-major
    int                n_tokens   = 0;
    int                proj_dim   = 0;
    int                n_mel_frames = 0;
    double             audio_s    = 0.0;
    double             mel_ms     = 0.0;
    double             encode_ms  = 0.0;
    double             total_ms   = 0.0;
};

// Native C++20 / ggml-vulkan LFM3-Omni audio encoder bridge.
// Selectively loads ONLY the ~117 MiB audio-encoder + projector tensors (`a.*`, `mm.a.*`)
// directly from an LFM3-Omni mmproj GGUF, skipping vision & decoder weights.
class OmniAudioEncoder {
public:
    OmniAudioEncoder();
    ~OmniAudioEncoder();

    OmniAudioEncoder(const OmniAudioEncoder &) = delete;
    OmniAudioEncoder & operator=(const OmniAudioEncoder &) = delete;
    OmniAudioEncoder(OmniAudioEncoder &&) noexcept;
    OmniAudioEncoder & operator=(OmniAudioEncoder &&) noexcept;

    bool load(const std::string & mmproj_gguf_path, OmniLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const OmniAudioConfig & config() const noexcept;
    const std::string & backend_name() const noexcept;

    // Encode mono float32 audio (automatically resampled to 16 kHz if sample_rate != 16000)
    // into LFM3-Omni multimodal audio embeddings [n_tokens, proj_dim].
    OmniEncodeResult encode(std::span<const float> audio, uint32_t sample_rate = 16000) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
