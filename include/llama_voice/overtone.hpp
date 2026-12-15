#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct OvertoneConfig {
    std::string variant        = "base"; // "base" (30.8M DualScaleConvAxialDiT) or "small" (18.7M UniformConvAxialDiT)
    uint32_t    sample_rate    = 48000;
    uint32_t    n_fft          = 2048;
    uint32_t    hop_length     = 512;
    uint32_t    n_freq         = 1024;
    uint32_t    in_channels    = 4;
    uint32_t    c1             = 64;
    uint32_t    c2             = 128;
    uint32_t    c3             = 0;
    uint32_t    dim            = 384;
    uint32_t    depth          = 8;
    uint32_t    num_heads      = 6;
    uint32_t    ffn_dim        = 1024;
    uint32_t    t_emb_dim      = 256;
    uint32_t    low_split_256  = 96;
    bool        use_gate       = true;
};

struct OvertoneLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
};

struct OvertoneOptions {
    int   steps         = 2;     // Flow-matching Euler steps (2 is official default)
    bool  midpoint      = false; // Optional 2nd-order midpoint solver (2x neural calls)
    float chunk_seconds = 2.72f; // Hann overlap-add chunk duration (256 frames at 48 kHz / hop 512)
    float overlap       = 0.25f; // Overlap fraction between adjacent chunks
    uint64_t seed       = 42;    // Deterministic prior noise seed
    bool  pause_gate    = false; // Suppress >8 kHz synthesis in silent/noise-only pauses (for vintage/noisy clips)
    bool  soft_limit    = false; // Optional gentle tanh peak guard at 0.96
};

struct OvertoneResult {
    std::vector<float> left_48k;    // Mono output (or stereo left channel) at 48 kHz
    std::vector<float> right_48k;   // Stereo right channel at 48 kHz (empty when mono output requested)
    uint32_t           sample_rate = 48000;
    int                channels    = 1;
    double             stft_ms     = 0.0;
    double             neural_ms   = 0.0;
    double             istft_ms    = 0.0;
    double             total_ms    = 0.0;
    double             rtf         = 0.0; // real-time factor (> 1.0 = faster than real-time)
    int                chunks      = 0;
};

// Engine #22: Native C++20/ggml 48 kHz Stereo/Mono Audio Bandwidth Extension & Codec Restoration
// (Apache-2.0 mrfakename/overtone: 2-step flow-matching 2D Conv U-Net + Axial DiT in cubic-compressed
// complex STFT space, no separate neural vocoder; 35 MiB Q8_0 / 59 MiB F16).
//
// Core uses:
//   1. Clean 24 kHz -> 48 kHz studio bandwidth extension for TTS (Breeze-TTS-2, OmniVoice, Reverb-TTS)
//      with 0.999+ actor identity lock and zero Vocos timbre coloration.
//   2. General 48 kHz stereo restoration of lossy MP3, AAC, Ogg, Opus, and lowpass music/podcasts/refs.
class OvertoneModel {
public:
    OvertoneModel();
    ~OvertoneModel();

    OvertoneModel(const OvertoneModel &) = delete;
    OvertoneModel & operator=(const OvertoneModel &) = delete;
    OvertoneModel(OvertoneModel &&) noexcept;
    OvertoneModel & operator=(OvertoneModel &&) noexcept;

    bool load(const std::string & gguf_path, OvertoneLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const OvertoneConfig & config() const noexcept;
    const std::string &    backend_name() const noexcept;
    void *                 raw_backend() const noexcept;
    void                   set_shared_allocr(void * shared) noexcept;
    size_t                 weight_bytes() const noexcept;

    // Enhance mono audio (any sample rate 8-48 kHz) to 48 kHz mono (downmixed from M/S STFT).
    OvertoneResult enhance_mono(
        std::span<const float> audio,
        uint32_t               input_sample_rate = 48000,
        OvertoneOptions        opts              = {});

    // Enhance stereo audio (any sample rate 8-48 kHz) to 48 kHz stereo.
    OvertoneResult enhance_stereo(
        std::span<const float> left,
        std::span<const float> right,
        uint32_t               input_sample_rate = 48000,
        OvertoneOptions        opts              = {});

    // Single-chunk deterministic parity helper: supply exact [4, 1024, T] prior noise `eps`
    // (row-major [c][f][t]) to verify exact numerical equivalence against PyTorch reference.
    OvertoneResult enhance_stereo_with_eps(
        std::span<const float> left_48k,
        std::span<const float> right_48k,
        std::span<const float> eps_4_1024_t,
        int                    steps    = 2,
        bool                   midpoint = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
