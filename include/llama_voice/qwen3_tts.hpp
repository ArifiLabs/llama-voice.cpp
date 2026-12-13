#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_voice {

struct Qwen3TtsLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 4;
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
};

struct Qwen3TtsSynthOptions {
    std::string speaker             = "ryan";
    std::string language            = "english"; // "auto", "en"/"english", "fr"/"french", etc.
    std::string instruct            = "";        // Natural-language emotion/prosody instruction (1.7B models)
    bool        non_streaming_mode  = true;
    int         max_new_tokens      = 600;       // 600 frames @ 12.5 Hz = 48 s max
    int         min_new_tokens      = 4;
    float       temperature         = 0.9f;
    int         top_k               = 50;
    float       top_p               = 1.0f;
    float       repetition_penalty  = 1.05f;
    float       sub_temperature     = 0.9f;
    int         sub_top_k           = 50;
    float       sub_top_p           = 1.0f;
    uint32_t    seed                = 42;
    bool        studio_fx           = false;
};

struct Qwen3TtsResult {
    std::vector<float> audio;             // 24 kHz mono float32 in [-1, 1]
    uint32_t           sample_rate = 24000;
    int                n_frames    = 0;   // Generated 12.5 Hz codec frames
    double             prefill_ms  = 0.0;
    double             talker_ms   = 0.0;
    double             cp_ms       = 0.0;
    double             decode_ms   = 0.0;
    double             ttfa_ms     = 0.0;
    double             total_ms    = 0.0;
    std::string        speaker;
    std::string        language;
};

struct Qwen3TtsConfig {
    std::string model_size     = "1b7";
    std::string model_type     = "custom_voice";
    std::string quant          = "q8_0";
    int         n_layers       = 28;
    int         hidden_size    = 2048;
    int         inter_size     = 6144;
    int         n_heads        = 16;
    int         n_kv_heads     = 8;
    int         head_dim       = 128;
    int         vocab_size     = 3072;
    int         text_vocab     = 151936;
    int         num_code_groups = 16;
    float       rms_eps        = 1e-6f;
    float       rope_theta     = 1000000.0f;

    int         cp_layers      = 5;
    int         cp_hidden      = 1024;
    int         cp_inter       = 3072;
    int         cp_heads       = 16;
    int         cp_kv_heads    = 8;
    int         cp_head_dim    = 128;
    int         cp_vocab       = 2048;
    float       cp_rms_eps     = 1e-6f;
    float       cp_rope_theta  = 1000000.0f;

    int32_t     im_start_id        = 151644;
    int32_t     im_end_id          = 151645;
    int32_t     assistant_id       = 77091;
    int32_t     tts_pad_id         = 151671;
    int32_t     tts_bos_id         = 151672;
    int32_t     tts_eos_id         = 151673;
    int32_t     codec_pad_id       = 2148;
    int32_t     codec_bos_id       = 2149;
    int32_t     codec_eos_id       = 2150;
    int32_t     codec_think_id     = 2154;
    int32_t     codec_nothink_id   = 2155;
    int32_t     codec_think_bos_id = 2156;
    int32_t     codec_think_eos_id = 2157;

    std::unordered_map<std::string, int32_t>     speakers;
    std::unordered_map<std::string, std::string> speaker_dialects;
    std::unordered_map<std::string, int32_t>     languages;
};

// Shared 12.5 Hz -> 24 kHz RVQ Speech Decoder (Qwen3TTSTokenizerV2Decoder).
class Qwen3TtsDecoder12Hz {
public:
    Qwen3TtsDecoder12Hz();
    ~Qwen3TtsDecoder12Hz();
    Qwen3TtsDecoder12Hz(const Qwen3TtsDecoder12Hz &) = delete;
    Qwen3TtsDecoder12Hz & operator=(const Qwen3TtsDecoder12Hz &) = delete;

    bool load(const std::string & gguf_path, Qwen3TtsLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;
    const std::string & backend_name() const noexcept;
    void * raw_backend() const noexcept;
    void set_shared_allocr(void * shared) noexcept;
    size_t weight_bytes() const noexcept;

    // Decode [n_frames * 16] frame-major RVQ codes (each frame has 16 codebooks in [0..2047])
    // into 24 kHz mono float32 PCM (n_frames * 1920 samples).
    std::vector<float> decode(const int32_t * codes_frame_major, int n_frames,
                              double * decode_ms_out = nullptr) const;

    // Causal left-halo streaming decode: decodes frames [emit_start .. emit_start + emit_frames)
    // using up to left_halo_frames (default 25 = 2.0 s) of preceding context frames from codes_frame_major,
    // returning ONLY the newly emitted emit_frames * 1920 samples (near bit-exact vs full offline decode).
    std::vector<float> decode_window(const int32_t * codes_frame_major,
                                     int             total_frames,
                                     int             emit_start,
                                     int             emit_frames,
                                     int             left_halo_frames = 25,
                                     double *        decode_ms_out    = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Engine #20: Native C++20/ggml Qwen3-TTS-12Hz (0.6B / 1.7B CustomVoice & VoiceDesign).
// Supports 9 premium multilingual timbres, 10 languages (EN, FR, DE, ES, IT, PT, ZH, JA, KO, RU),
// and natural-language emotion/prosody instruction control on Vulkan0 GPU or CPU.
class Qwen3TtsModel {
public:
    Qwen3TtsModel();
    ~Qwen3TtsModel();
    Qwen3TtsModel(const Qwen3TtsModel &) = delete;
    Qwen3TtsModel & operator=(const Qwen3TtsModel &) = delete;

    static bool is_qwen3_tts_gguf(const std::string & gguf_path);
    static std::vector<std::string> peek_speakers(const std::string & gguf_path);
    static std::string normalize_language(const std::string & lang);

    bool load(const std::string & talker_gguf,
              const std::string & decoder_gguf,
              Qwen3TtsLoadOptions opts = {},
              std::string *       err  = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const Qwen3TtsConfig & config() const noexcept;
    const std::string &    backend_name() const noexcept;
    void *                 raw_backend() const noexcept;
    void                   set_shared_allocr(void * shared) noexcept;
    size_t                 weight_bytes() const noexcept;
    std::vector<std::string> list_speakers() const;

    Qwen3TtsResult synthesize(const std::string &          text,
                              const Qwen3TtsSynthOptions & opts = {});

    // True causal streaming synthesis: emits 24 kHz PCM chunks via on_chunk(pcm, is_final)
    // as soon as first_chunk_frames (default 10 = 0.80 s) are generated, then every chunk_frames (16 = 1.28 s).
    // Return false from on_chunk to abort immediately (e.g. barge-in).
    using StreamCallback = std::function<bool(std::span<const float> pcm_24k, bool is_final)>;
    Qwen3TtsResult synthesize_stream(const std::string &          text,
                                     const Qwen3TtsSynthOptions & opts,
                                     const StreamCallback &       on_chunk,
                                     int                          first_chunk_frames = 10,
                                     int                          chunk_frames       = 16,
                                     int                          left_halo_frames   = 25);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
