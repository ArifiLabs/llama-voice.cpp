#pragma once

#include "llama_voice/voice_profile.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct HiggsEncoderConfig {
    uint32_t              sample_rate          = 24000;
    uint32_t              semantic_sample_rate = 16000;
    uint32_t              hop_length           = 960;
    uint32_t              n_codebooks          = 8;
    uint32_t              codebook_size        = 1024;
    uint32_t              codebook_dim         = 64;
    uint32_t              hidden_size          = 1024;
    uint32_t              acoustic_dim         = 256;
    uint32_t              semantic_dim         = 768;
    uint32_t              semantic_downsample  = 2;
    std::vector<uint32_t> downsampling_ratios  = {8, 5, 4, 2, 3};

    uint32_t              hubert_n_layers      = 12;
    uint32_t              hubert_n_heads       = 12;
    uint32_t              hubert_pos_groups    = 16;
    uint32_t              hubert_pos_kernel    = 128;
    float                 hubert_ln_eps        = 1e-5f;
    std::vector<uint32_t> hubert_conv_kernels  = {10, 3, 3, 3, 3, 2, 2};
    std::vector<uint32_t> hubert_conv_strides  = {5, 2, 2, 2, 2, 2, 2};
};

struct HiggsEncoderLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
};

struct HiggsEncodeStats {
    double resample_ms = 0.0;
    double semantic_ms = 0.0;
    double acoustic_ms = 0.0;
    double rvq_ms      = 0.0;
    double total_ms    = 0.0;
    int    n_frames    = 0;
    int    speech_frames = 0;
};

// Pure C++20/ggml Higgs Audio V2 Codec Encoder (DAC Acoustic Encoder + HuBERT Semantic Encoder + 8-stage RVQ).
// Enables zero-Python native voice cloning from any mono/stereo WAV file directly into a Reverb VoiceProfile.
class HiggsCodecEncoder {
public:
    HiggsCodecEncoder();
    ~HiggsCodecEncoder();
    HiggsCodecEncoder(const HiggsCodecEncoder &) = delete;
    HiggsCodecEncoder & operator=(const HiggsCodecEncoder &) = delete;
    HiggsCodecEncoder(HiggsCodecEncoder &&) noexcept;
    HiggsCodecEncoder & operator=(HiggsCodecEncoder &&) noexcept;

    bool load(const std::string & gguf_path, HiggsEncoderLoadOptions opts = {}, std::string * err = nullptr);
    bool is_loaded() const noexcept;
    void unload();

    const HiggsEncoderConfig & config() const noexcept;
    const std::string &        backend_name() const noexcept;

    // Encode raw mono float32 audio at `sample_rate` into [8, n_frames] row-major RVQ codes.
    // Automatically resamples to 24 kHz (Kaiser-sinc), applies raise_quiet, and pads to hop_length.
    std::vector<int32_t> encode_codes(
        std::span<const float> audio_mono,
        int                    sample_rate,
        int *                  out_n_frames = nullptr,
        HiggsEncodeStats *     stats        = nullptr);

    // Build a complete VoiceProfile ready for ReverbPipeline::synthesize() or VoiceProfile::save_binary().
    VoiceProfile enroll(
        std::span<const float> audio_mono,
        int                    sample_rate,
        const std::string &    transcript,
        const std::string &    name     = "cloned",
        const std::string &    language = "en",
        bool                   prepare_transcript = true,
        HiggsEncodeStats *     stats    = nullptr);

    // Exposed audio helpers matching reverb_tts.audio for unit testing and parity verification.
    static std::vector<float> resample_sinc(
        std::span<const float> in,
        int                    orig_freq,
        int                    new_freq,
        bool                   kaiser_best = true);
    static void raise_quiet(std::vector<float> & audio);
    static int  compute_speech_frames(std::span<const float> audio_24k, int sample_rate = 24000, int frame_rate = 25);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
