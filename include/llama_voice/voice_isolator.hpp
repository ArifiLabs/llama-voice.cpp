#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace llama_voice {

struct VoiceIsolatorConfig {
    int   sample_rate             = 48000;
    int   n_fft                   = 2048;
    int   hop_length              = 480;
    int   width                   = 512;
    int   num_heads               = 8;
    int   mamba_state             = 16;
    int   mamba_conv              = 4;
    int   mamba_expand            = 2;
    int   attention_window_frames = 1200;
    int   lookahead_frames        = 2;
    float correction_bound        = 0.5f;
    bool  causal                  = true;
    bool  exclusive_time          = true;
    bool  exclusive_band          = false;

    std::vector<int>                lookahead_choices = {0, 2, 4};
    std::vector<std::string>        block_types       = {"transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer"};
    std::vector<std::pair<int,int>> band_edges; // [start_bin, end_bin) covering [0, n_fft/2 + 1)
};

struct VoiceIsolatorLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
};

struct VoiceIsolatorStats {
    double resample_ms = 0.0;
    double stft_ms     = 0.0;
    double backbone_ms = 0.0;
    double mamba_ms    = 0.0;
    double decode_ms   = 0.0;
    double total_ms    = 0.0;
    double audio_s     = 0.0;
    int    n_frames    = 0;
};

// Pure C++20/ggml native implementation of Inworld Voice Isolator v1 (48 kHz Band-Split Dual-Path
// Attention + Mamba-1 SSM denoiser). Loads stock realtime.gguf directly on shared Vulkan0 or CPU,
// eliminating external inworld-worker / libaudiocpp / libswresample processes.
class VoiceIsolatorModel {
public:
    VoiceIsolatorModel();
    ~VoiceIsolatorModel();
    VoiceIsolatorModel(const VoiceIsolatorModel &) = delete;
    VoiceIsolatorModel & operator=(const VoiceIsolatorModel &) = delete;
    VoiceIsolatorModel(VoiceIsolatorModel &&) noexcept;
    VoiceIsolatorModel & operator=(VoiceIsolatorModel &&) noexcept;

    bool load(const std::string & gguf_path, VoiceIsolatorLoadOptions opts = {}, std::string * err = nullptr);
    bool is_loaded() const noexcept;
    void unload();

    const VoiceIsolatorConfig & config() const noexcept;
    const std::string &         backend_name() const noexcept;

    // Denoise mono float32 audio at `sample_rate` (automatically resamples to 48 kHz and back to `sample_rate`).
    std::vector<float> isolate(
        std::span<const float> audio_mono,
        int                    sample_rate,
        VoiceIsolatorStats *   stats = nullptr);

    // Convenience: denoise 16 kHz PCM16 and optionally STFT phase-preserving blend at `blend_strength` (0..1).
    std::vector<int16_t> isolate_pcm16(
        std::span<const int16_t> pcm16,
        int                      sample_rate,
        float                    blend_strength = 0.35f,
        VoiceIsolatorStats *     stats          = nullptr);

    // Causal incremental streaming API for 16 kHz mono PCM16 (processes 200 ms chunks while speaking
    // so end-of-speech latency drops to ~120 ms with zero external inworld-worker subprocess).
    void stream_reset();
    void stream_push_pcm16(std::span<const int16_t> pcm16_16k);
    std::vector<int16_t> stream_finish_pcm16(float blend_strength = 0.35f, VoiceIsolatorStats * stats = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
