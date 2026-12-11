#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_voice {

struct CohereAsrConfig {
    uint32_t sample_rate      = 16000;
    uint32_t n_mels           = 128;
    uint32_t n_fft            = 512;
    uint32_t win_length       = 400;
    uint32_t hop_length       = 160;
    float    preemphasis      = 0.97f;
    float    max_audio_clip_s = 35.0f;
    float    overlap_chunk_s  = 5.0f;

    uint32_t enc_d_model      = 768;
    uint32_t enc_n_layers     = 24;
    uint32_t enc_n_heads      = 8;
    uint32_t enc_head_dim     = 96;
    uint32_t enc_ffn_dim      = 2304;
    uint32_t enc_conv_kernel  = 9;
    uint32_t enc_sub_factor   = 8;
    uint32_t enc_sub_channels = 256;
    float    enc_rms_eps      = 2.44140625e-10f;
    float    enc_rope_theta   = 10000.0f;

    uint32_t dec_d_model      = 1024;
    uint32_t dec_n_layers     = 4;
    uint32_t dec_n_heads      = 8;
    uint32_t dec_n_kv_heads   = 4;
    uint32_t dec_head_dim     = 128;
    uint32_t dec_ffn_dim      = 3072;
    uint32_t dec_vocab_size   = 16384;
    uint32_t dec_max_pos      = 4096;
    float    dec_rms_eps      = 2.44140625e-10f;
    float    dec_rope_theta   = 10000.0f;

    int32_t  tok_bos          = 4;
    int32_t  tok_eos          = 3;
    int32_t  tok_pad          = 2;
    int32_t  tok_dec_start    = 13764;
    int32_t  tok_soc          = 7;
    int32_t  tok_pnc          = 5;
    int32_t  tok_nopnc        = 6;
    int32_t  tok_verbatim     = 221;
    int32_t  tok_clean        = 222;
    int32_t  tok_unklang      = 21;
    std::unordered_map<std::string, int32_t> lang_to_id;

    bool     has_align        = false;
    uint32_t align_ctc_layer  = 8;
    uint32_t align_wb_layer   = 18;
    uint32_t align_ctc_vocab  = 14965;
    uint32_t align_wb_hidden  = 256;
    uint32_t align_wb_kernel  = 5;
    int32_t  align_blank_id   = 14964;
    std::vector<uint32_t> align_wb_dilations = {1, 2, 4, 8};
};

struct CohereAsrLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
    bool   load_align     = true; // set false to skip 10 ms alignment head weights (~20-55 MiB saved)
};

struct CohereAsrDecodeOptions {
    std::string language          = "en";   // ISO code (14 languages) or "" / "auto" -> <|unklang|>
    bool        clean_mode        = false;  // false = verbatim, true = clean (strips fillers/stutters)
    bool        punctuation       = true;   // true = <|pnc|>, false = <|nopnc|>
    bool        word_timestamps   = false;  // 2-step 80 ms CTC + 10 ms dilated-conv DP word alignment
    int         max_tokens        = 256;    // max new tokens per <=35s audio chunk
    int         beam_size         = 1;      // 1 = greedy; 2..6 = prefix-shared Tree-KV beam search
    float       beam_prune_margin = 4.5f;   // prune rival beams > margin nats behind leader
    float       hotword_boost     = 2.2f;   // per-token shallow-fusion prefix boost (refunded on abort!)
    float       hotword_max_boost = 7.0f;   // max total boost per hotword phrase
    float       length_penalty    = 0.6f;   // beam length normalization exponent
    bool        phonetic_snap     = true;   // general phonetic keyterm snap when hotwords are loaded
    int         long_batch_size   = 0;      // >35s chunk batch size (0 = auto [4], 1 = serial, 2..8 = batched)
};

struct CohereAsrBatchItem {
    std::span<const float> audio;
    uint32_t               sample_rate   = 16000;
    CohereAsrDecodeOptions opts          = {};
    double                 time_offset_s = 0.0;
};

struct CohereAsrWord {
    std::string word;
    double      start_s = 0.0;
    double      end_s   = 0.0;
};

struct CohereAsrPhraseScore {
    float              avg_logprob     = -100.0f; // Mean log P(tok_i | tok_<i, audio)
    float              min_tok_logprob = -100.0f; // Worst single-token log P (anti-homophone guard)
    float              avg_margin      = -100.0f; // Mean [log P(target) - log max_v P(v)] <= 0 (exact LLR)
    float              min_tok_margin  = -100.0f; // Worst single-token log-prob deficit vs greedy argmax
    double             ms              = 0.0;
    std::vector<float> tok_logprobs;
    std::vector<float> tok_margins;
};

struct CohereAsrResult {
    std::string                text;
    std::vector<int32_t>       tokens;
    std::vector<CohereAsrWord> words;
    double                     audio_s     = 0.0;
    double                     mel_ms      = 0.0;
    double                     encode_ms   = 0.0;
    double                     decode_ms   = 0.0;
    double                     align_ms    = 0.0;
    double                     total_ms    = 0.0;
    int                        enc_frames  = 0;
    float                      avg_logprob = 0.0f;
    float                      avg_prob    = 1.0f;
};

// Pure C++20 / ggml-vulkan + CPU native engine for Apache-2.0 Cohere Transcribe 2.0 & 2.0 Nano
// (RoPE QK-Norm FastConformer + 4/8-layer GQA Decoder + Prefix-Shared Tree-KV Dynamic Hotword
// Shallow Fusion + 2-Step 10 ms Word Timestamp Alignment). Zero Python, zero PyTorch.
class CohereAsrModel {
public:
    CohereAsrModel();
    ~CohereAsrModel();

    CohereAsrModel(const CohereAsrModel &) = delete;
    CohereAsrModel & operator=(const CohereAsrModel &) = delete;
    CohereAsrModel(CohereAsrModel &&) noexcept;
    CohereAsrModel & operator=(CohereAsrModel &&) noexcept;

    static bool is_cohere_asr_gguf(const std::string & gguf_path);

    bool load(const std::string & gguf_path, CohereAsrLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const CohereAsrConfig & config() const noexcept;
    const std::string &     backend_name() const noexcept;
    void *                  raw_backend() const noexcept;
    void                    set_shared_allocr(void * allocr) noexcept;

    // Caller-supplied dynamic domain/name hotwords (zero hardcoded words).
    // Weighted variant accepts per-term relative multiplier (default 1.0f; e.g. from vocabulary.json).
    void   set_hotwords(const std::vector<std::string> & phrases);
    void   set_weighted_hotwords(const std::vector<std::pair<std::string, float>> & weighted_phrases);
    size_t hotword_count() const noexcept;

    // Transcribe mono float32 audio (automatically resamples to 16 kHz and splits >30s on quiet valleys,
    // auto-batching multi-chunk long recordings for higher throughput).
    CohereAsrResult transcribe(
        std::span<const float> audio,
        uint32_t               sample_rate = 16000,
        CohereAsrDecodeOptions opts        = {});

    // Native batched offline transcription: runs multiple clips (or >35 s chunks) through padded
    // batched Conformer encoder + batched independent-KV decoder passes (~1.5x to 3x throughput).
    // Invokes optional on_item_done(original_index, result) as each recording finishes.
    std::vector<CohereAsrResult> transcribe_batch(
        const std::vector<CohereAsrBatchItem> &              items,
        int                                                  max_batch_size = 8,
        std::function<void(size_t, const CohereAsrResult &)> on_item_done   = nullptr);

    // SentencePiece-style BPE encode / decode using embedded GGUF vocabulary & merges.
    std::vector<int32_t> encode_phrase(const std::string & phrase) const;
    std::string          decode_tokens(std::span<const int32_t> tokens) const;

    // Exact Neyman-Pearson teacher-forced acoustic LLR scoring on the ALREADY-CACHED 24-layer
    // Conformer encoder cross-attention K/V from the most recent transcribe() call (~2 ms, 0 extra VRAM).
    CohereAsrPhraseScore score_phrase_cached(const std::vector<int32_t> & phrase_tokens);

    // Subtitle & OpenAI verbose_json formatters (includes word-level timestamps when available).
    static std::string format_srt(const CohereAsrResult & res);
    static std::string format_vtt(const CohereAsrResult & res);
    static std::string format_verbose_json(const CohereAsrResult & res, const std::string & language = "en");

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
