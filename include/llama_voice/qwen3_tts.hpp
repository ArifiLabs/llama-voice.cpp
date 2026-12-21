#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_voice {

struct Qwen3TtsLoadOptions {
    bool   use_vulkan        = true;
    int    gpu_device        = 0;
    int    cpu_threads       = 4;
    void * shared_backend    = nullptr;
    void * shared_allocr     = nullptr;
    bool   decoder_force_cpu = false;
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

    // Exact zero-recompute stateful causal streaming state: persists pre_transformer's full
    // sliding-window KV cache (71 frames), all causal Conv1d left-context tails, and BigVGAN
    // ConvTranspose1d overlap tails on the active backend so every 80 ms frame is decoded once
    // with zero left-context recomputation and zero chunk boundary seams.
    class StreamState {
    public:
        StreamState();
        ~StreamState();
        StreamState(const StreamState &) = delete;
        StreamState & operator=(const StreamState &) = delete;
        StreamState(StreamState &&) noexcept;
        StreamState & operator=(StreamState &&) noexcept;

        void reset();
        int  frames_decoded() const noexcept;
        bool is_valid() const noexcept;

    private:
        friend class Qwen3TtsDecoder12Hz;
        struct StateImpl;
        std::unique_ptr<StateImpl> state_;
    };

    bool                         stateful_streaming_enabled() const noexcept;
    std::unique_ptr<StreamState> create_stream() const;
    std::vector<float>           decode_stream(StreamState &   state,
                                               const int32_t * codes_frame_major,
                                               int             n_frames,
                                               double *        decode_ms_out = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Thread-safe live text-token feed for true bidirectional text->audio streaming
// (Qwen3-TTS non_streaming_mode=false). Callers (e.g. LLM SSE stream or Wyoming
// synthesize-chunk loop) push incremental UTF-8 text deltas while Qwen3TtsModel
// simultaneously generates acoustic frames and emits 24 kHz PCM chunks.
// Buffers deltas to exact Qwen2 BPE word boundaries (splitting BEFORE ASCII/UTF-8
// whitespace so leading-space "Ġword" merges stay bit-identical to full-text BPE).
class Qwen3TtsTextFeed {
public:
    void push_text(const std::string & delta) {
        if (delta.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (finished_ || cancelled_) return;
        pending_.append(delta);
        flush_word_boundaries_locked(/*flush_all=*/false);
        cv_.notify_all();
    }

    void finish() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!finished_) {
            finished_ = true;
            flush_word_boundaries_locked(/*flush_all=*/true);
            cv_.notify_all();
        }
    }

    void cancel() {
        std::lock_guard<std::mutex> lk(mu_);
        cancelled_ = true;
        finished_  = true;
        cv_.notify_all();
    }

    bool is_finished() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return finished_;
    }

    bool is_cancelled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cancelled_;
    }

    // Drain currently committed BPE-safe text segments; optionally waits up to timeout_ms
    // if empty and not yet finished/cancelled.
    bool pop_ready(std::vector<std::string> & out, int timeout_ms = 0) {
        std::unique_lock<std::mutex> lk(mu_);
        if (ready_.empty() && !finished_ && !cancelled_ && timeout_ms > 0) {
            cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
                return !ready_.empty() || finished_ || cancelled_;
            });
        }
        bool got = false;
        while (!ready_.empty()) {
            out.push_back(std::move(ready_.front()));
            ready_.pop_front();
            got = true;
        }
        return got;
    }

private:
    void flush_word_boundaries_locked(bool flush_all) {
        if (flush_all) {
            if (!pending_.empty()) {
                ready_.push_back(std::move(pending_));
                pending_.clear();
            }
            return;
        }
        // Split strictly BEFORE whitespace transitions following a non-space character so each
        // committed segment matches Qwen2 BPE's leading-space ("Ġword") merge boundaries identically!
        size_t cut = 0;
        bool saw_non_space = false;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const unsigned char ch = static_cast<unsigned char>(pending_[i]);
            const bool is_sp = (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r');
            if (!is_sp) {
                saw_non_space = true;
            } else if (saw_non_space) {
                cut = i; // keep pending_[i] (the space) attached to the NEXT word!
                saw_non_space = false;
            }
        }
        if (cut > 0) {
            ready_.push_back(pending_.substr(0, cut));
            pending_.erase(0, cut);
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::string             pending_;
    std::deque<std::string> ready_;
    bool                    finished_  = false;
    bool                    cancelled_ = false;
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
    const std::string &    decoder_backend_name() const noexcept;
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

    // True bidirectional text-to-audio streaming synthesis (non_streaming_mode=false):
    // Starts Talker prefill as soon as min_start_tokens arrive from `feed`, adds each subsequent
    // text token on the fly per generated 12.5 Hz frame (never terminating before feed.finish()),
    // and emits causal 24 kHz PCM chunks via `on_chunk` before the full text even finishes arriving.
    Qwen3TtsResult synthesize_text_stream(Qwen3TtsTextFeed &           feed,
                                          const Qwen3TtsSynthOptions & opts,
                                          const StreamCallback &       on_chunk,
                                          int                          first_chunk_frames = 8,
                                          int                          chunk_frames       = 10,
                                          int                          left_halo_frames   = 25,
                                          int                          min_start_tokens   = 2,
                                          int                          wait_token_ms      = 60);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llama_voice
