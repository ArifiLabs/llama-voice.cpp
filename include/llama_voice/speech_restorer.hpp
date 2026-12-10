#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct SpeechRestorerConfig {
    uint32_t sample_rate        = 48000;
    uint32_t n_fft              = 2048;
    uint32_t hop_length         = 512;
    uint32_t n_mels             = 80;
    uint32_t dim                = 512;
    uint32_t intermediate_dim   = 1536;
    uint32_t num_layers         = 8;
    float    default_cutoff_hz  = 4000.0f;
};

struct SpeechRestorerLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
};

struct SpeechRestoreOptions {
    // Linkwitz-Riley cubic Hermite crossover frequency (Hz):
    //   > 0 (default 4000 Hz): preserves exact denoised low-band phase/timbre (< cutoff)
    //       and replaces > cutoff with freshly regenerated 48 kHz studio harmonics.
    //   <= 0: full generative Vocos neural-vocoder phase + magnitude regeneration.
    float lr_cutoff_hz       = 4000.0f;
    int   lr_transition_bins = 256;
    bool  soft_limit         = true; // Gentle peak guard at 0.94 to prevent clipping
};

struct SpeechRestoreResult {
    std::vector<float> audio_48k;
    uint32_t           sample_rate = 48000;
    double             stft_ms     = 0.0;
    double             neural_ms   = 0.0;
    double             istft_ms    = 0.0;
    double             merge_ms    = 0.0;
    double             total_ms    = 0.0;
    double             rtf         = 0.0; // real-time factor (> 1.0 = faster than real-time)
};

// Engine #15: Native C++20/ggml 48 kHz Generative Studio Speech Restorer & Bandwidth Extender
// (Apache-2.0 LavaSR v2 Vocos 8-layer ConvNeXt + ISTFTHead + Linkwitz-Riley FastLRMerge, ~15-28 MiB GGUF).
//
// Two core uses:
//   1. Coupled after DPDFNet-8 on noisy speech (0-5 dB): regenerates clean-phase upper harmonics
//      above the discriminative masking ceiling.
//   2. Standalone 8/16/24 kHz -> 48 kHz studio voice upscaler for calls, mics, or 24 kHz TTS.
class SpeechRestorerModel {
public:
    SpeechRestorerModel();
    ~SpeechRestorerModel();

    SpeechRestorerModel(const SpeechRestorerModel &) = delete;
    SpeechRestorerModel & operator=(const SpeechRestorerModel &) = delete;
    SpeechRestorerModel(SpeechRestorerModel &&) noexcept;
    SpeechRestorerModel & operator=(SpeechRestorerModel &&) noexcept;

    bool load(const std::string & gguf_path, SpeechRestorerLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const SpeechRestorerConfig & config() const noexcept;
    const std::string &          backend_name() const noexcept;
    void *                       raw_backend() const noexcept;
    void                         set_shared_allocr(void * shared) noexcept;
    size_t                       weight_bytes() const noexcept;

    // Restores / bandwidth-extends mono audio of any sample rate (8-48 kHz) to 48 kHz studio PCM.
    SpeechRestoreResult restore(
        std::span<const float> audio,
        uint32_t               input_sample_rate = 48000,
        SpeechRestoreOptions   opts              = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
