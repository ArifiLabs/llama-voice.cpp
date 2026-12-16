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
    float       trailing_pad_s    = 0.0f;   // optional trailing silence pad (e.g. 0.32s for partial Smart-EOS peeks)
};

enum class CohereAsrStreamLatency {
    Low,      // 0.32 s AlignAtt lookahead (4 encoder frames)
    Balanced, // 0.64 s AlignAtt lookahead (8 encoder frames, default)
    Accurate, // 1.28 s AlignAtt lookahead (16 encoder frames)
};

inline float cohere_stream_latency_threshold_s(CohereAsrStreamLatency preset) noexcept {
    switch (preset) {
        case CohereAsrStreamLatency::Low:      return 0.32f;
        case CohereAsrStreamLatency::Balanced: return 0.64f;
        case CohereAsrStreamLatency::Accurate: return 1.28f;
    }
    return 0.64f;
}

inline bool parse_cohere_stream_latency(const std::string & s, CohereAsrStreamLatency & out) noexcept {
    if (s == "low" || s == "fast")               { out = CohereAsrStreamLatency::Low;      return true; }
    if (s == "balanced" || s == "default")       { out = CohereAsrStreamLatency::Balanced; return true; }
    if (s == "accurate" || s == "high")          { out = CohereAsrStreamLatency::Accurate; return true; }
    return false;
}

inline const char * cohere_stream_latency_name(CohereAsrStreamLatency preset) noexcept {
    switch (preset) {
        case CohereAsrStreamLatency::Low:      return "low";
        case CohereAsrStreamLatency::Balanced: return "balanced";
        case CohereAsrStreamLatency::Accurate: return "accurate";
    }
    return "balanced";
}

// Zero-training AlignAtt + 0.32 s trailing silence padding streaming configuration
// (inspired by Papi et al. AlignAtt / june-oh transcribe2-streaming, Apache-2.0).
struct CohereAsrStreamOptions {
    std::string language          = "en";   // ISO code (14 languages) or "" / "auto" -> <|unklang|>
    bool        clean_mode        = false;  // false = verbatim, true = clean
    bool        punctuation       = true;   // true = <|pnc|>, false = <|nopnc|>
    float       threshold_s       = 0.64f;  // AlignAtt lookahead threshold (0.32 low / 0.64 balanced / 1.28 accurate)
    float       step_s            = 0.50f;  // Audio step interval between incremental AlignAtt decodes
    float       pad_s             = 0.32f;  // Trailing zero-silence pad appended before non-final encode
    float       sink_s            = 0.08f;  // Leading frame-0 attention sink ignored by AlignAtt (1 frame @ 80 ms)
    float       max_window_s      = 30.0f;  // Word-boundary sliding window cap (clamped <= 34 s)
    int         wait_steps        = 2;      // Steps to wait before first non-final commit (1 when VAD-gated, 2 ungated)
    int         max_toks_per_step = 0;      // 0 = auto max(1, int(10 * step_s))
    float       min_speech_rms    = 1e-4f;  // Causal digital-silence open gate (-80 dBFS; 0 disables)
    bool        phonetic_snap     = false;  // Optional final-step phonetic hotword snap on stream_finish()
    // Explicit decoder cross-attention alignment heads {(layer, head)}; empty = auto:
    //   - Cohere 2.0 2B (8 dec layers): tuned top-6 {(3,5),(6,3),(5,5),(4,4),(4,3),(7,0)} (97% hit)
    //   - Cohere 2.0 Nano (4 dec layers): all heads of layer L-2 (layer 2, 95% hit)
    std::vector<std::pair<int, int>> align_heads;

    void set_latency(CohereAsrStreamLatency preset) noexcept {
        threshold_s = cohere_stream_latency_threshold_s(preset);
    }
};

struct CohereAsrStreamUpdate {
    double      audio_time_s     = 0.0;  // Stream clock position in seconds when this step ran
    std::string text;                    // All committed text so far (monotonically growing, never revised)
    std::string new_text;                // Incremental text appended by this step
    bool        is_final         = false;
    double      compute_ms       = 0.0;  // Compute time for this step
    double      encode_ms        = 0.0;
    double      decode_ms        = 0.0;
    double      total_compute_ms = 0.0;  // Cumulative compute time across the stream so far
    int         new_tokens       = 0;    // Tokens newly committed on this step
    int         window_slides    = 0;    // Word-boundary window slides performed so far
    float       avg_logprob      = 0.0f; // Mean token logprob across committed stream tokens
    float       avg_prob         = 1.0f; // Mean token probability across committed stream tokens
};

// Caller-owned lightweight state for a single AlignAtt live stream (~a few KB CPU RAM;
// multiple sessions can share one loaded CohereAsrModel with 0 extra VRAM).
struct CohereAsrStreamState {
    CohereAsrStreamOptions   opts;
    std::vector<float>       audio_16k;         // Active encoder window (<= ~30 s @ 16 kHz)
    uint64_t                 dropped_samples  = 0;
    uint64_t                 next_step_idx    = 1;
    int                      active_steps     = 0;
    bool                     speech_opened    = false;
    std::vector<int32_t>     committed_toks;    // Committed tokens inside active window
    std::vector<int>         committed_frames;  // Attended 80 ms encoder frame for each committed token
    std::vector<std::string> done_segments;     // Finalized text from evicted >30 s windows
    std::string              shown_text;        // Monotonic UTF-8-safe emitted string so far
    int                      window_slides    = 0;
    double                   total_compute_ms = 0.0;
    double                   sum_logprob      = 0.0;
    double                   sum_prob         = 0.0;
    int                      scored_tokens    = 0;
    // Last step cross-attention diagnostics (for tests/telemetry)
    float                    last_att_sum     = 0.0f;
    int                      last_att_frame   = -1;

    void reset() {
        audio_16k.clear();
        dropped_samples  = 0;
        next_step_idx    = 1;
        active_steps     = 0;
        speech_opened    = false;
        committed_toks.clear();
        committed_frames.clear();
        done_segments.clear();
        shown_text.clear();
        window_slides    = 0;
        total_compute_ms = 0.0;
        sum_logprob      = 0.0;
        sum_prob         = 0.0;
        scored_tokens    = 0;
        last_att_sum     = 0.0f;
        last_att_frame   = -1;
    }

    void reset(const CohereAsrStreamOptions & new_opts) {
        opts = new_opts;
        reset();
    }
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

    // Zero-reencode forced-prefix continuation decoding on the ALREADY-CACHED 24-layer Conformer
    // encoder K/V from the most recent transcribe() call (~10-25 ms CPU / ~4 ms GPU, 0 extra VRAM).
    // Prefills [last_prompt..., prefix_tokens...] and decodes ONLY the continuation tokens following
    // prefix_tokens (ideal for wake-preroll boundary recovery when far-field acoustic distortion causes
    // unconstrained decoding to mishear the leading wake phrase and corrupt the first command word).
    CohereAsrResult decode_with_prefix_cached(
        const std::vector<int32_t> & prefix_tokens,
        CohereAsrDecodeOptions       opts = {});

    // Zero-training AlignAtt + 0.32 s silence-padded streaming (never-revised monotonic output,
    // forced-prefix continuation, and automatic 30 s word-boundary window sliding).
    // Note: CohereAsrStreamState is caller-owned; calls on the same model instance must be serialized.
    std::vector<CohereAsrStreamUpdate> stream_push(
        CohereAsrStreamState & state,
        std::span<const float> audio,
        uint32_t               sample_rate = 16000);

    // Finalize remaining audio without AlignAtt stop rule or trailing pad, and reset `state`
    // (preserving `state.opts` for the next utterance).
    CohereAsrStreamUpdate stream_finish(CohereAsrStreamState & state);

    // Resolved default AlignAtt cross-attention heads {(layer, head)} for this loaded model depth.
    std::vector<std::pair<int, int>> default_align_heads() const;
    static std::vector<std::pair<int, int>> default_align_heads_for_config(uint32_t dec_n_layers, uint32_t dec_n_heads);

    // Strip any incomplete trailing multi-byte UTF-8 sequence or U+FFFD replacement bytes.
    static std::string trim_incomplete_utf8(const std::string & s);

    // Subtitle & OpenAI verbose_json formatters (includes word-level timestamps when available).
    static std::string format_srt(const CohereAsrResult & res);
    static std::string format_vtt(const CohereAsrResult & res);
    static std::string format_verbose_json(const CohereAsrResult & res, const std::string & language = "en");

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
