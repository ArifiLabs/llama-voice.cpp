#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct VoxLockLoadOptions {
    int  cpu_threads = 0;    // 0 = auto (clamped 2..8 physical cores)
    bool use_simd    = true; // Kill-switch: GGML_ARIFI_VOXLOCK_SIMD=0 forces scalar reference
};

struct VoxLockConfig {
    std::string quant          = "f16";
    int         sample_rate    = 16000;
    int         n_fft          = 512;
    int         hop_length     = 128;
    int         nband          = 32;
    int         feature_dim    = 128;
    int         lstm_hidden    = 256;
    int         num_repeat     = 6;
    int         attn_heads     = 2;
    int         ecapa_channels = 512;
    int         ecapa_mels     = 80;
    float       subband_eps    = 1.1920929e-7f;
    float       norm_eps       = 1e-5f;
};

// Precomputed target-speaker conditioning (computed once per target speaker from 2-5 s reference audio).
struct VoxLockEnrollment {
    std::vector<float> enroll_n;      // [257, n_stft_frames] row-major (normalized STFT magnitudes for TFMap)
    std::vector<float> k;             // [32, 2, 64, n_ctx_frames] pre-projected CrossFuse keys
    std::vector<float> v;             // [32, 2, n_ctx_frames, 64] pre-projected CrossFuse values
    int                n_stft_frames = 0;
    int                n_ctx_frames  = 0;
    double             enroll_ms     = 0.0;
    std::string        speaker_name;

    bool valid() const noexcept {
        return n_stft_frames > 0 && n_ctx_frames > 0 && !enroll_n.empty() && !k.empty() && !v.empty();
    }
};

struct VoxLockStats {
    double      audio_s   = 0.0;
    double      enroll_ms = 0.0;
    double      stft_ms   = 0.0;
    double      infer_ms  = 0.0;
    double      istft_ms  = 0.0;
    double      total_ms  = 0.0;
    int         n_frames  = 0;
    std::string backend;
};

// Engine #19: Native C++20/ggml streaming Target-Speaker Extraction / Voice Isolation
// (Apache-2.0 arbazsiddiqui/voxlock: causal 6-repeat TSE_BSRNN_SPK + ECAPA_TDNN_GLOB_c512).
// Runs purely on CPU with AVX-512/VNNI/AVX2 SIMD (0 MiB VRAM, 27 MiB Q8_0 GGUF) at
// 24 ms streaming algorithmic latency (8 ms STFT hop), isolating a single enrolled speaker
// out of heavy overlapping human speech.
class VoxLockModel {
public:
    VoxLockModel();
    ~VoxLockModel();

    VoxLockModel(const VoxLockModel &) = delete;
    VoxLockModel & operator=(const VoxLockModel &) = delete;
    VoxLockModel(VoxLockModel &&) noexcept;
    VoxLockModel & operator=(VoxLockModel &&) noexcept;

    static bool is_voxlock_gguf(const std::string & gguf_path);

    bool load(const std::string & gguf_path, VoxLockLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const VoxLockConfig & config() const noexcept;
    const std::string &   backend_name() const noexcept;
    size_t                weight_bytes() const noexcept;

    // Enroll a target speaker from a reference clip (typically 2-5 s, resampled to 16 kHz if needed).
    VoxLockEnrollment enroll(std::span<const float> ref_pcm, int sample_rate = 16000,
                             const std::string & speaker_name = "") const;

    // Offline / chunked target-speaker isolation (exact match to causal streaming with carried LSTM state).
    std::vector<float> isolate(std::span<const float>    mix_pcm,
                               int                       sample_rate,
                               const VoxLockEnrollment & enrollment,
                               VoxLockStats *            stats        = nullptr,
                               int                       chunk_frames = 64) const;

    // Low-level stateful chunk step on raw padded waveform segment of length (K*128 + 384).
    // Returns K windowed 512-sample synthesis frames [K * 512] and updates LSTM state (h, c) [6*32*256].
    std::vector<float> process_stft_chunk(std::span<const float>    padded_wav,
                                          const VoxLockEnrollment & enrollment,
                                          std::vector<float> &      h_state,
                                          std::vector<float> &      c_state,
                                          VoxLockStats *            stats = nullptr) const;

    // Stateful real-time streaming isolator (feed arbitrary 16 kHz blocks -> get isolated 16 kHz blocks).
    class Stream {
    public:
        Stream(const VoxLockModel & model, VoxLockEnrollment enrollment, int chunk_frames = 3);
        ~Stream();
        Stream(const Stream &) = delete;
        Stream & operator=(const Stream &) = delete;

        void reset();
        // Feed 16 kHz mono float32 mixture samples; emits newly completed isolated 16 kHz samples.
        std::vector<float> feed(std::span<const float> pcm_16k);
        // Flush remaining buffered audio at end of utterance.
        std::vector<float> flush();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    std::unique_ptr<Stream> create_stream(VoxLockEnrollment enrollment, int chunk_frames = 3) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
