#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_voice {

struct WhisperConfig {
    uint32_t sample_rate     = 16000;
    uint32_t n_mels          = 80;
    uint32_t n_vocab         = 51865;
    uint32_t n_audio_ctx     = 1500;
    uint32_t n_audio_state   = 384;
    uint32_t n_audio_head    = 6;
    uint32_t n_audio_layer   = 4;
    uint32_t n_audio_ffn     = 1536;
    uint32_t n_text_ctx      = 448;
    uint32_t n_text_state    = 384;
    uint32_t n_text_head     = 6;
    uint32_t n_text_layer    = 4;
    uint32_t n_text_ffn      = 1536;
    bool     is_multilingual = true;
    int32_t  sot_id          = 50258;
    int32_t  eot_id          = 50257;
    int32_t  transcribe_id   = 50359;
    int32_t  translate_id    = 50358;
    int32_t  notimestamps_id = 50363;
    int32_t  nospeech_id     = 50362;
    int32_t  ts_begin_id     = 50364;
    std::unordered_map<std::string, int32_t> lang_to_id;
};

struct WhisperLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
};

struct WhisperTranscribeOptions {
    std::string language          = "en";  // ISO-639-1 code (99 languages for multilingual models)
    bool        translate         = false; // Translate speech to English
    bool        timestamps        = false; // Emit segment start/end timestamps using Whisper timestamp tokens
    bool        vad_longform      = true;  // Split >30s audio cleanly on silence pauses instead of mid-word
    int         max_tokens        = 224;   // Max generated text tokens per 30s window
    int         beam_size         = 1;     // 1 = greedy; 2..6 = Prefix-Shared Tree-KV Beam Search
    float       length_penalty    = 0.6f;  // Wu et al. beam length normalization exponent
    float       beam_prune_margin = 5.5f;  // Dynamic beam pruning margin in nats
    float       hotword_boost     = 2.2f;  // Per-token shallow-fusion boost in nats (refunded on prefix abort)
    float       hotword_max_boost = 7.5f;  // Cumulative cap per phrase in nats
    bool        phonetic_snap     = true;  // Apply general phonetic keyterm snap when hotwords are loaded
};

struct WhisperSegment {
    double               start_s = 0.0;
    double               end_s   = 0.0;
    std::string          text;
    std::vector<int32_t> tokens;
};

struct WhisperResult {
    std::string                 text;
    std::vector<int32_t>        tokens;
    std::vector<WhisperSegment> segments;
    double                      audio_s     = 0.0;
    double                      mel_ms      = 0.0;
    double                      encode_ms   = 0.0;
    double                      decode_ms   = 0.0;
    double                      total_ms    = 0.0;
    float                       avg_logprob = 0.0f;
    float                       avg_prob    = 1.0f;
};

// Pure C++20/ggml OpenAI Whisper STT engine (tiny / base / small / medium / large-v3 / large-v3-turbo,
// 80 or 128 mels, 99 languages) running natively on shared Vulkan0 or CPU with zero Python.
class WhisperSttModel {
public:
    WhisperSttModel();
    ~WhisperSttModel();
    WhisperSttModel(const WhisperSttModel &) = delete;
    WhisperSttModel & operator=(const WhisperSttModel &) = delete;
    WhisperSttModel(WhisperSttModel &&) noexcept;
    WhisperSttModel & operator=(WhisperSttModel &&) noexcept;

    // Fast GGUF metadata check: returns true if file has general.architecture == "whisper".
    static bool is_whisper_gguf(const std::string & gguf_path);

    bool load(const std::string & gguf_path, WhisperLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const WhisperConfig & config() const noexcept;
    const std::string &   backend_name() const noexcept;
    void *                raw_backend() const noexcept;

    // Transcribe mono float32 audio (automatically resampled to 16 kHz; handles >30s via 30s windows).
    WhisperResult transcribe(
        std::span<const float> audio,
        uint32_t               sample_rate = 16000,
        WhisperTranscribeOptions opts      = {});

    std::string decode_tokens(std::span<const int32_t> tokens) const;
    std::vector<int32_t> encode_phrase(const std::string & phrase, bool leading_space = true) const;

    // Dynamic domain hotwords / keyterms (zero hardcoded vocabulary; supports per-term weights)
    void   set_hotwords(const std::vector<std::string> & phrases);
    void   set_weighted_hotwords(const std::vector<std::pair<std::string, float>> & phrases);
    void   clear_hotwords();
    size_t hotword_count() const noexcept;

    // Subtitle / OpenAI response formatters
    static std::string format_srt(const std::vector<WhisperSegment> & segments);
    static std::string format_vtt(const std::vector<WhisperSegment> & segments);
    static std::string format_verbose_json(const WhisperResult & result, const std::string & language = "en");

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
