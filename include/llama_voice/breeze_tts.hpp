#pragma once

#include "llama_voice/qwen3_tts.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct BreezeTtsLoadOptions {
    bool   use_vulkan        = true;
    int    gpu_device        = 0;
    int    cpu_threads       = 4;
    void * shared_backend    = nullptr;
    void * shared_allocr     = nullptr;
    bool   decoder_force_cpu = false;
};

struct BreezeTtsSynthOptions {
    std::string          speaker             = "S0"; // "S0".."S9" or ""
    std::string          instruct            = "";   // Natural-language Voice Design / Voice Direction prompt
    std::string          ref_wav_path        = "";   // Optional reference audio WAV for Voice Clone / Direction
    std::string          ref_text            = "";   // Transcript of reference audio (required with ref_wav_path / ref_codes)
    std::vector<int32_t> ref_codes;                  // Optional pre-encoded [T_ref * 16] frame-major Mimi codes
    float                guidance_scale      = 2.0f; // Single CFG scale (tts_instruction / single-CFG edit; <=1 disables CFG)
    float                guidance_scale_ref  = 0.0f; // Dual CFG reference scale (>0 with guidance_scale_ins>0 enables 3-branch Dual CFG)
    float                guidance_scale_ins  = 0.0f; // Dual CFG instruction scale (e.g., 2.0)
    int                  max_new_tokens      = 750;  // 750 frames @ 12.5 Hz = 60 s max
    int                  min_new_tokens      = 4;
    float                temperature         = 0.9f;
    int                  top_k               = 50;
    float                top_p               = 1.0f;
    float                repetition_penalty  = 1.1f; // Applied only to generated CB0 codec tokens
    float                depth_temperature   = 0.9f;
    int                  depth_top_k         = 50;
    float                depth_top_p         = 1.0f;
    uint32_t             seed                = 42;
    bool                 studio_fx           = false;
};

struct BreezeTtsResult {
    std::vector<float> audio;             // 24 kHz mono float32 in [-1, 1]
    uint32_t           sample_rate   = 24000;
    int                n_frames      = 0; // Generated 12.5 Hz codec frames
    int                cfg_branches  = 1; // 1 = unguided, 2 = single CFG, 3 = dual CFG
    std::string        mode;              // tts_plain / tts_instruction / ref_clone_tata / ref_edit_tata
    double             text_enc_ms   = 0.0;
    double             ref_enc_ms    = 0.0;
    double             prefill_ms    = 0.0;
    double             backbone_ms   = 0.0;
    double             depth_ms      = 0.0;
    double             decode_ms     = 0.0;
    double             ttfa_ms       = 0.0;
    double             total_ms      = 0.0;
};

struct BreezeTtsConfig {
    std::string quant = "q8_0";

    // Text encoder (26L T5Gemma2)
    int   te_vocab_size          = 262158;
    int   te_n_layers            = 26;
    int   te_hidden_size         = 1152;
    int   te_inter_size          = 6912;
    int   te_n_heads             = 4;
    int   te_n_kv_heads          = 1;
    int   te_head_dim            = 256;
    float te_rms_eps             = 1e-6f;
    float te_query_pre_attn      = 256.0f;
    int   te_sliding_window      = 512;
    int   te_eoi_token_id        = 256000;
    float te_rope_theta_sliding  = 10000.0f;
    float te_rope_theta_full     = 1000000.0f;
    float te_rope_factor_full    = 8.0f;
    std::vector<int32_t> te_full_attn_layers = {5, 11, 17, 23};

    // Backbone (28L Qwen3)
    int   bb_n_layers            = 28;
    int   bb_hidden_size         = 2048;
    int   bb_inter_size          = 6144;
    int   bb_n_heads             = 16;
    int   bb_n_kv_heads          = 8;
    int   bb_head_dim            = 128;
    float bb_rms_eps             = 1e-6f;
    float bb_rope_theta          = 1000000.0f;

    // Codec / audio token geometry
    int   num_codebooks          = 16;
    int   codebook_size          = 2048;
    int   audio_vocab_size       = 2051;
    int   backbone_eos_id        = 2051;
    int   codebook_eos_id        = 0;
    int   codebook_pad_id        = 2050;
    int   audio_token_id         = 262144;
    int   audio_eos_token_id     = 262145;

    // Depth decoder (12L Llama3)
    int   dd_n_layers            = 12;
    int   dd_hidden_size         = 1024;
    int   dd_inter_size          = 8192;
    int   dd_n_heads             = 8;
    int   dd_n_kv_heads          = 2;
    int   dd_head_dim            = 128;
    float dd_rms_eps             = 1e-5f;
    float dd_rope_theta          = 500000.0f;
    float dd_rope_factor         = 32.0f;
    float dd_rope_low_freq       = 0.001953125f;
    float dd_rope_high_freq      = 0.0078125f;
    int   dd_rope_orig_max_pos   = 16;
};

// Native C++20/ggml Mimi 24 kHz -> 12.5 Hz 16-codebook RVQ Speech Encoder.
// Powers zero-Python Voice Cloning and Voice Direction for Breeze-TTS-2 (and future 12Hz encoders).
class Qwen3TtsEncoder12Hz {
public:
    Qwen3TtsEncoder12Hz();
    ~Qwen3TtsEncoder12Hz();
    Qwen3TtsEncoder12Hz(const Qwen3TtsEncoder12Hz &) = delete;
    Qwen3TtsEncoder12Hz & operator=(const Qwen3TtsEncoder12Hz &) = delete;

    bool load(const std::string & gguf_path, BreezeTtsLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;
    const std::string & backend_name() const noexcept;
    void set_shared_allocr(void * shared) noexcept;
    size_t weight_bytes() const noexcept;

    // Encode 24 kHz mono float32 PCM -> [out_frames * 16] frame-major RVQ codes in [0..2047].
    std::vector<int32_t> encode(const float * pcm_24k, size_t n_samples,
                                int & out_frames, double * encode_ms_out = nullptr) const;

    // Read a WAV file (any PCM16/PCM24/F32 sample rate/channels), convert to 24 kHz mono, and encode.
    std::vector<int32_t> encode_wav_file(const std::string & wav_path,
                                         int & out_frames,
                                         double * encode_ms_out = nullptr,
                                         std::string * err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Engine #21: Native C++20/ggml Breeze-TTS-2 (T5Gemma2 26L + Qwen3 28L + Llama3 12L Depth Decoder).
// Supports Voice Design (tts_instruction), inline vocal events ((laugh), (sigh), (clears throat)),
// zero-shot Voice Cloning (ref_clone_tata), and Voice Direction via Dual CFG (ref_edit_tata).
// Shares Qwen3TtsDecoder12Hz for 12.5 Hz -> 24 kHz waveform reconstruction with zero duplicate VRAM.
class BreezeTtsModel {
public:
    BreezeTtsModel();
    ~BreezeTtsModel();
    BreezeTtsModel(const BreezeTtsModel &) = delete;
    BreezeTtsModel & operator=(const BreezeTtsModel &) = delete;

    static bool is_breeze_tts_gguf(const std::string & gguf_path);
    static std::string select_mode(const BreezeTtsSynthOptions & opts);

    bool load(const std::string & model_gguf,
              const std::string & decoder_gguf,
              const std::string & encoder_gguf = "",
              BreezeTtsLoadOptions opts        = {},
              std::string *       err          = nullptr);

    bool load_with_shared_decoder(const std::string &   model_gguf,
                                  Qwen3TtsDecoder12Hz * shared_decoder,
                                  const std::string &   encoder_gguf = "",
                                  BreezeTtsLoadOptions  opts         = {},
                                  std::string *         err          = nullptr);

    void unload();
    bool is_loaded() const noexcept;
    bool has_encoder() const noexcept;

    const BreezeTtsConfig & config() const noexcept;
    const std::string &     backend_name() const noexcept;
    const std::string &     decoder_backend_name() const noexcept;
    void *                  raw_backend() const noexcept;
    void                    set_shared_allocr(void * shared) noexcept;
    size_t                  weight_bytes() const noexcept;

    // Debug / test helper: tokenize text with the embedded Gemma-3 BPE tokenizer.
    std::vector<int32_t> tokenize(const std::string & text, bool add_bos = true) const;

    // Pre-encode a reference WAV once for repeated cloning / direction calls.
    std::vector<int32_t> encode_reference_wav(const std::string & wav_path,
                                              int & out_frames,
                                              double * encode_ms_out = nullptr,
                                              std::string * err = nullptr) const;

    // Persistent sidecar cache (<ref_wav>.breeze.codes) storing pre-encoded 12.5 Hz Mimi codes
    // + optional ref_text with (file_size, mtime_ns) validation so voice cloning skips the 107 MiB
    // Mimi encoder completely (0 ms ref encode, 0 MiB encoder VRAM).
    static bool save_codes_cache(const std::string &          cache_path,
                                 const std::vector<int32_t> & codes,
                                 int                          n_frames,
                                 uint64_t                     src_file_size = 0,
                                 int64_t                      src_mtime_ns  = 0,
                                 const std::string &          ref_text      = "");
    static bool load_codes_cache(const std::string &    cache_path,
                                 std::vector<int32_t> & out_codes,
                                 int &                  out_frames,
                                 uint64_t               expected_file_size = 0,
                                 int64_t                expected_mtime_ns  = 0,
                                 std::string *          out_ref_text       = nullptr);

    BreezeTtsResult synthesize(const std::string &          text,
                               const BreezeTtsSynthOptions & opts = {});

    // True causal streaming synthesis: emits 24 kHz PCM chunks via on_chunk(pcm, is_final)
    // using shared Qwen3TtsDecoder12Hz::decode_window() for sub-second TTFA.
    using StreamCallback = std::function<bool(std::span<const float> pcm_24k, bool is_final)>;
    BreezeTtsResult synthesize_stream(const std::string &          text,
                                      const BreezeTtsSynthOptions & opts,
                                      const StreamCallback &       on_chunk,
                                      int                          first_chunk_frames = -1,
                                      int                          chunk_frames       = 8,
                                      int                          left_halo_frames   = 25);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
