#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

struct MoonshineConfig {
    uint32_t sample_rate            = 16000;
    uint32_t frame_len              = 80;   // 5 ms at 16 kHz
    float    cmvn_eps               = 1e-6f;
    bool     enc_ln_unit_offset     = true;

    uint32_t enc_n_layers           = 14;
    uint32_t enc_d_model            = 768;
    uint32_t enc_n_heads            = 10;
    uint32_t enc_head_dim           = 64;
    uint32_t enc_ffn_dim            = 3072;
    std::vector<std::pair<int, int>> sliding_windows;

    uint32_t dec_n_layers           = 14;
    uint32_t dec_d_model            = 640;
    uint32_t dec_n_heads            = 10;
    uint32_t dec_head_dim           = 64;
    uint32_t dec_ffn_dim            = 2560;
    uint32_t vocab_size             = 32768;
    float    partial_rotary_factor  = 0.5f;
    float    rope_theta             = 10000.0f;
    int32_t  bos_id                 = 1;
    int32_t  eos_id                 = 2;
    int32_t  pad_id                 = 0;
};

struct MoonshineLoadOptions {
    bool   use_vulkan     = true;
    int    gpu_device     = 0;
    int    cpu_threads    = 8;
    void * shared_backend = nullptr;
    void * shared_allocr  = nullptr;
};

struct MoonshineResult {
    std::string          text;
    std::vector<int32_t> tokens;
    double               audio_s     = 0.0;
    double               encode_ms   = 0.0;
    double               decode_ms   = 0.0;
    double               total_ms    = 0.0;
    int                  enc_frames  = 0;
    float                avg_logprob = 0.0f; // Mean log(max_softmax_prob) across emitted tokens
    float                avg_prob    = 1.0f; // Mean max_softmax_prob across emitted tokens
};

struct MoonshinePhraseScore {
    float              avg_logprob     = -100.0f; // Mean log P(tok_i | tok_<i, audio)
    float              min_tok_logprob = -100.0f; // Worst single-token log P (anti-homophone guard)
    float              avg_margin      = -100.0f; // Mean [log P(target) - log max_v P(v)] <= 0 (exact LLR)
    float              min_tok_margin  = -100.0f; // Worst single-token log-prob deficit vs greedy argmax
    double             ms              = 0.0;
    std::vector<float> tok_logprobs;
    std::vector<float> tok_margins;
};

class MoonshineSttModel {
public:
    MoonshineSttModel();
    ~MoonshineSttModel();

    MoonshineSttModel(const MoonshineSttModel &) = delete;
    MoonshineSttModel & operator=(const MoonshineSttModel &) = delete;
    MoonshineSttModel(MoonshineSttModel &&) noexcept;
    MoonshineSttModel & operator=(MoonshineSttModel &&) noexcept;

    bool load(const std::string & gguf_path, MoonshineLoadOptions opts = {}, std::string * err = nullptr);
    void unload();
    bool is_loaded() const noexcept;

    const MoonshineConfig & config() const noexcept;
    const std::string & backend_name() const noexcept;
    void * raw_backend() const noexcept;

    // Transcribe mono float32 audio (automatically resampled if sample_rate != 16000).
    MoonshineResult transcribe(std::span<const float> audio, uint32_t sample_rate = 16000, int max_tokens = 0);

    // True incremental streaming API (16 kHz mono float32):
    // Encodes audio incrementally during speech using exact per-layer sliding-window KV caches
    // + 3-frame lookahead buffers (bit-exact to offline transcribe()), so stream_finish() only
    // encodes the final <=240 ms tail before running the decoder!
    void            stream_reset();
    int             stream_push(std::span<const float> audio_16k);
    // Non-destructive streaming peek: decodes all audio pushed so far WITHOUT mutating
    // rolling encoder state or discarding pending PCM, so the caller can either commit the
    // returned result immediately (zero double-STT!) or keep calling stream_push() bit-exactly.
    MoonshineResult stream_peek(int max_tokens = 32);
    MoonshineResult stream_finish(int max_tokens = 0);

    // Pre-warm all streaming tail & decoder Vulkan shader buckets (N=1..8 mmvq, aligned/unaligned
    // small/medium/large matmul & flash-attn, plus multi-token cached decoder) so Turn #1 and every
    // subsequent real-world utterance length runs without lazy pipeline compilation spikes.
    void            warmup_streaming();

    // Decode token IDs using embedded Moonshine SentencePiece/BPE vocab.
    std::string decode_tokens(std::span<const int32_t> tokens) const;

    // Encode a phrase using embedded Moonshine SentencePiece/BPE vocab + merges.
    std::vector<int32_t> encode_phrase(const std::string & phrase) const;

    // Teacher-forced acoustic log-likelihood scoring on the ALREADY-ENCODED GPU k_cross/v_cross
    // cache from the most recent transcribe()/stream_finish() (~4 ms, 0 extra VRAM, 100% phrase-agnostic).
    MoonshinePhraseScore score_phrase_cached(
        std::span<const int32_t> target_tokens,
        std::span<const int32_t> prefix_tokens = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
