#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct KokoroVoiceInfo {
    std::string id;       // e.g., "af_heart", "bm_george", "jf_alpha"
    std::string language; // "en-us", "en-gb", "es", "fr", "hi", "it", "ja", "pt-br", "zh"
};

struct KokoroLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
};

struct KokoroSynthOptions {
    std::string voice          = "af_heart";
    float       speed          = 1.0f;
    float       sentence_gap_s = 0.12f;
    uint64_t    rng_seed       = 42;
    bool        zero_noise     = false; // Deterministic SineGen for exact parity testing
    bool        is_phonemes    = false; // Treat input text directly as Kokoro IPA phonemes (all 9 languages)
    bool        studio_fx      = false;
};

struct KokoroSynthResult {
    std::vector<float> audio;
    uint32_t           sample_rate = 24000;
    double             frontend_ms = 0.0;
    double             bert_ms     = 0.0;
    double             pred_ms     = 0.0;
    double             dec_ms      = 0.0;
    double             istft_ms    = 0.0;
    double             total_ms    = 0.0;
    int                num_frames  = 0;
};

// Pure C++20/ggml (Vulkan / Metal / CPU) Kokoro-82M Multilingual TTS engine (54 voices, 24 kHz, single GGUF).
class KokoroTtsModel {
public:
    KokoroTtsModel();
    ~KokoroTtsModel();

    KokoroTtsModel(const KokoroTtsModel &) = delete;
    KokoroTtsModel & operator=(const KokoroTtsModel &) = delete;
    KokoroTtsModel(KokoroTtsModel &&) noexcept;
    KokoroTtsModel & operator=(KokoroTtsModel &&) noexcept;

    static bool                         is_kokoro_gguf(const std::string & gguf_path);
    // Zero-VRAM / zero-weight metadata-only voice list read (< 1 ms) for lazy Kokoro loading.
    static std::vector<KokoroVoiceInfo> peek_voices(const std::string & gguf_path);

    bool load(const std::string & gguf_path, KokoroLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    uint32_t                             sample_rate() const noexcept;
    const std::string &                  backend_name() const noexcept;
    void *                               raw_backend() const noexcept;
    void                                 set_shared_allocr(void * allocr) noexcept;
    const std::vector<KokoroVoiceInfo> & voices() const noexcept;
    bool                                 has_voice(const std::string & name) const noexcept;
    std::string                          resolve_voice(const std::string & name) const;

    // Convert text to Kokoro IPA phonemes (English US/GB via embedded CMUdict + neural KG2P;
    // multilingual Latin-script fallback; or pass raw IPA directly with is_phonemes=true).
    std::string          text_to_ipa(const std::string & sentence, const std::string & lang = "en-us") const;
    std::vector<int32_t> ipa_to_ids(const std::string & ipa) const;

    // Synthesize text (or raw IPA if opts.is_phonemes=true) into 24 kHz float32 audio.
    KokoroSynthResult synthesize(const std::string & text, const KokoroSynthOptions & opts = {}) const;

    // Progressive clause-pipelined synthesis: splits text into natural clauses (low-TTFA first clause)
    // and invokes `on_chunk(audio_f32, clause_ms)` as each clause finishes (return false to cancel).
    KokoroSynthResult synthesize_stream(
        const std::string & text,
        const KokoroSynthOptions & opts,
        const std::function<bool(std::span<const float>, double)> & on_chunk) const;

    // Synthesize a single utterance directly from Kokoro token IDs (without leading/trailing 0 pad).
    KokoroSynthResult synthesize_ids(
        std::span<const int32_t>   ids,
        const KokoroSynthOptions & opts = {},
        const float *              external_style_256 = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
