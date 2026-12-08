#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace llama_voice {
namespace dsp {

struct MmseLsaConfig {
    int   sample_rate          = 16000;
    int   fft_size             = 512;    // 32 ms @ 16 kHz (power of 2: 256 or 512)
    int   hop_size             = 128;    // 8 ms @ 16 kHz (4x overlap sqrt-Hann WOLA)
    float max_attenuation_db   = -12.0f; // Soft attenuation floor (-12 dB ideal pre-stage before DPDFNet8)
    float alpha_dd             = 0.96f;  // Ephraim-Malah decision-directed a priori SNR smoothing
    float alpha_psd            = 0.85f;  // Minimum Statistics periodogram smoothing
    float bias_comp            = 2.05f;  // Martin (2001) minimum-statistics bias compensation (D=128, alpha=0.85)
    int   subwin_count         = 8;      // Number of circular sub-windows (8 x 16 = 128 frames ~ 1.02s)
    int   subwin_frames        = 16;     // Frames per sub-window (~128 ms @ 8 ms hop)
    float noise_gate_dbfs      = -60.0f; // Below this noise floor, bypass attenuation (100% transparent)
    bool  enable_omlsa_spp     = true;   // Cohen (2001) OM-LSA speech presence probability modulation
};

struct MmseLsaStats {
    double audio_s                = 0.0;
    double process_ms             = 0.0;
    int    frames_processed       = 0;
    float  est_noise_dbfs         = -96.0f; // Estimated stationary broadband noise floor (dBFS)
    float  avg_suppression_db     = 0.0f;   // Average noise-band attenuation applied (dB, >= 0)
    float  speech_preservation    = 1.0f;   // Mean gain on high-SNR speech bins [0..1]
};

// Pure-physics, zero-VRAM causal stationary broadband noise pre-suppressor:
// Martin (2001) Minimum Statistics noise PSD tracker + Ephraim-Malah (1985) MMSE-LSA
// log-spectral amplitude estimator with Cohen (2001) OM-LSA speech-presence modulation.
//
// Designed to lift extreme stationary noise (-3 to -6 dB hood fan, AC, exhaust, engine hum)
// by +8-12 dB into DPDFNet8's optimal operating window while remaining 100% transparent
// (G = 1.0) on clean speech, whispers, and non-stationary competing TV dialogue.
class MmseLsaDenoiser {
public:
    explicit MmseLsaDenoiser(const MmseLsaConfig & cfg = {});
    ~MmseLsaDenoiser();

    MmseLsaDenoiser(MmseLsaDenoiser &&) noexcept;
    MmseLsaDenoiser & operator=(MmseLsaDenoiser &&) noexcept;
    MmseLsaDenoiser(const MmseLsaDenoiser &) = delete;
    MmseLsaDenoiser & operator=(const MmseLsaDenoiser &) = delete;

    const MmseLsaConfig & config() const noexcept;
    MmseLsaStats          stats() const noexcept;
    void                  reset() noexcept;

    // Causal streaming API (zero-latency aligned hop-by-hop float32 / PCM16)
    std::vector<float>   process_f32(std::span<const float> audio);
    std::vector<float>   flush_f32();
    std::vector<int16_t> process_pcm16(std::span<const int16_t> pcm16);

    // Offline / utterance batch convenience (bit-exact aligned with input length)
    std::vector<float>   process_clip_f32(std::span<const float> audio, MmseLsaStats * out_stats = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dsp
} // namespace llama_voice
