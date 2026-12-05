#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct KaleVoiceInfo {
    std::string              id;
    std::string              name;
    std::string              accent;      // "en-us" or "en-gb"
    std::string              description;
    std::vector<std::string> aliases;
};

struct KaleLoadOptions {
    int cpu_threads = 8;
};

struct KaleSynthOptions {
    std::string voice          = "kenzie";
    float       speed          = 1.0f;
    float       sentence_gap_s = 0.12f;
    uint64_t    rng_seed       = 42;
    bool        zero_noise     = false;
    bool        studio_fx      = false;
};

struct KaleSynthResult {
    std::vector<float> audio;
    uint32_t           sample_rate = 24000;
    double             frontend_ms = 0.0;
    double             bert_ms     = 0.0;
    double             pred_ms     = 0.0;
    double             dec_ms      = 0.0;
    double             vocoder_ms  = 0.0;
    double             total_ms    = 0.0;
    int                num_frames  = 0;
};

struct KaleDebugOutputs {
    std::vector<float>   bert_out;    // [L, 192]
    std::vector<int32_t> durations;   // [L]
    std::vector<float>   f0;          // [2T]
    std::vector<float>   n_pred;      // [2T]
    std::vector<float>   asr;         // [192, T]
    std::vector<float>   dec_out;     // [128, 2T]
    std::vector<float>   head_out;    // [2T, 1282]
    std::vector<float>   head_out_b;  // [2T, 96]
    std::vector<float>   harm_src;    // [2T * 300]
};

class KaleTtsModel {
public:
    KaleTtsModel();
    ~KaleTtsModel();

    KaleTtsModel(const KaleTtsModel &) = delete;
    KaleTtsModel & operator=(const KaleTtsModel &) = delete;
    KaleTtsModel(KaleTtsModel &&) noexcept;
    KaleTtsModel & operator=(KaleTtsModel &&) noexcept;

    bool load(const std::string & gguf_path, KaleLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    uint32_t sample_rate() const noexcept;
    const std::vector<KaleVoiceInfo> & voices() const noexcept;
    bool has_voice(const std::string & name_or_id) const noexcept;
    std::string resolve_voice(const std::string & name_or_id) const;

    // Pure C++20 English text -> IPA -> Kokoro-native token IDs (per sentence).
    std::string text_to_ipa(const std::string & sentence, const std::string & accent = "en-us") const;
    std::vector<int32_t> ipa_to_ids(const std::string & ipa, const std::string & accent = "en-us") const;

    // Synthesize English text (handles normalization, sentence splitting, G2P, and synthesis).
    KaleSynthResult synthesize(const std::string & text, const KaleSynthOptions & opts = {}) const;

    // Synthesize a single sentence directly from Kokoro-native phoneme token IDs (without leading/trailing 0 pad).
    KaleSynthResult synthesize_ids(
        std::span<const int32_t> ids,
        const KaleSynthOptions & opts = {},
        const float * external_noise  = nullptr,
        KaleDebugOutputs * debug_out  = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
