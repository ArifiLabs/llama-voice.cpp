#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct ApBweConfig {
    uint32_t sample_rate       = 48000;
    uint32_t lr_sample_rate    = 8000;
    uint32_t n_fft             = 1024;
    uint32_t hop_length        = 80;
    uint32_t win_length        = 320;
    uint32_t n_bins            = 513;
    uint32_t dim               = 512;
    uint32_t intermediate_dim  = 1536;
    uint32_t num_layers        = 8;
    float    default_cutoff_hz = 3880.0f;
};

struct ApBweLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
};

struct ApBweOptions {
    // Low-band preservation crossover in Hz:
    //   0.0f  = use model's default_cutoff_hz (e.g. 3880 Hz for 8k->48k, 7760 Hz for 16k->48k, 11640 Hz for 24k->48k)
    //  <0.0f  = auto-detect spectral rolloff cutoff directly from input audio
    //  >0.0f  = explicit crossover frequency in Hz (clean original spectrum below cutoff stays 100% untouched)
    float cutoff_hz        = 0.0f;
    float xfade_hz         = 300.0f; // Smooth raised-cosine crossfade width around cutoff_hz
    float mix              = 1.0f;   // 0.0..1.0 wet/dry intensity blend strictly on the synthesized high band
    float air_tilt_db      = 0.0f;   // Optional gentle high-shelf tilt (dB at 20 kHz, linear ramp from 10 kHz)
    bool  pause_gate       = false;  // Opt-in: mute >cutoff high-band synthesis during dead silent pauses (for noisy/vintage recordings)
    bool  stereo_mid_side  = false;  // When restoring stereo: false = dual-mono L/R batch, true = Mid/Side coherent stereo
    float chunk_seconds    = 6.0f;   // Dynamic exact-length for <= chunk_seconds; Hann overlap-add above
    float overlap_seconds  = 0.5f;   // Overlap between adjacent chunks on long files
    bool  soft_limit       = true;   // Gentle tanh peak guard above 0.92
};

struct ApBweResult {
    std::vector<float> left_48k;        // Mono output (or stereo left channel) at 48 kHz
    std::vector<float> right_48k;       // Stereo right channel at 48 kHz (empty for mono)
    uint32_t           sample_rate      = 48000;
    int                channels         = 1;
    float              effective_cutoff = 0.0f;
    double             stft_ms          = 0.0;
    double             neural_ms        = 0.0;
    double             istft_ms         = 0.0;
    double             total_ms         = 0.0;
    double             rtf              = 0.0; // real-time factor (> 1.0 = faster than real-time)
    int                chunks           = 0;
};

// Engine #23: Native C++20/ggml MIT AP-BWE 48 kHz Speech Bandwidth Extender
// (yxlu-0102/AP-BWE: dual-stream 8-layer ConvNeXt predicting explicit high-frequency amplitude
// AND phase in one deterministic forward pass, zero diffusion noise, ~33.8 MiB Q8_0 GGUF).
//
// Features:
//   - Dynamic exact-length execution (no fixed 21 s padding waste) + Hann overlap-add chunking
//   - True batched B=2 stereo (dual-mono L/R or Mid/Side phase-coherent stereo)
//   - Auto-cutoff spectral rolloff detection + smooth cosine low-band lock
//   - Pause-floor gating, high-band wet/dry mix, optional >10 kHz air tilt
//   - Zero-copy CWHN ggml_conv_2d_dw_direct + fused NORM_MUL_ADD on Vulkan & AVX-512 CPU
class ApBweModel {
public:
    ApBweModel();
    ~ApBweModel();

    ApBweModel(const ApBweModel &) = delete;
    ApBweModel & operator=(const ApBweModel &) = delete;
    ApBweModel(ApBweModel &&) noexcept;
    ApBweModel & operator=(ApBweModel &&) noexcept;

    static bool is_ap_bwe_gguf(const std::string & gguf_path);

    bool load(const std::string & gguf_path, ApBweLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const ApBweConfig & config() const noexcept;
    const std::string & backend_name() const noexcept;
    void *              raw_backend() const noexcept;
    void                set_shared_allocr(void * shared) noexcept;
    size_t              weight_bytes() const noexcept;

    // Auto-detect effective input bandwidth cutoff (Hz) from a 48 kHz mono signal.
    static float detect_cutoff_hz(std::span<const float> audio_48k, uint32_t sr = 48000);

    // Restore mono speech (any input sample rate 8..48 kHz) to 48 kHz mono.
    ApBweResult enhance_mono(
        std::span<const float> audio,
        uint32_t               input_sample_rate = 48000,
        ApBweOptions           opts              = {});

    // Restore stereo speech (any input sample rate 8..48 kHz) to 48 kHz stereo (batched B=2).
    ApBweResult enhance_stereo(
        std::span<const float> left,
        std::span<const float> right,
        uint32_t               input_sample_rate = 48000,
        ApBweOptions           opts              = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
