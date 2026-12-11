#pragma once

#include "llama_voice/sidechat.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <regex>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Persistent fail-open POSIX child process bridge for streaming 16 kHz mono PCM16 voice isolators
// (protocol: write uint32 LE 0xFFFFFFFF to reset, [uint32 byte_len][pcm16] to stream, 0 to finish
// and read back exact byte_len filtered PCM16; blends via phase-preserving STFT magnitude mask).
class StreamingAudioFilter {
public:
    StreamingAudioFilter(std::vector<std::string> argv, float blend_strength = 0.35f, int finish_timeout_ms = 1000);
    ~StreamingAudioFilter();

    StreamingAudioFilter(const StreamingAudioFilter &) = delete;
    StreamingAudioFilter & operator=(const StreamingAudioFilter &) = delete;

    bool start();
    void stop();

    // Exclusive per-utterance streaming lifecycle (non-blocking fail-open if busy or recovering)
    bool acquire();
    bool feed(std::span<const int16_t> pcm16, size_t total_bytes);
    bool finish(std::span<const int16_t> original, std::vector<int16_t> & out_pcm16);
    void release();

    float blend_strength() const noexcept { return blend_strength_; }

private:
    bool spawn_locked();
    void kill_locked();
    bool write_all_timeout(int fd, const void * buf, size_t n, int timeout_ms);
    bool read_all_timeout(int fd, void * buf, size_t n, int timeout_ms);

    std::vector<std::string> argv_;
    float                    blend_strength_    = 0.35f;
    int                      finish_timeout_ms_ = 1000;
    int                      retry_cooldown_s_  = 30;

    std::mutex               mu_;
    int                      pid_       = -1;
    int                      fd_in_     = -1;
    int                      fd_out_    = -1;
    bool                     busy_      = false;
    std::chrono::steady_clock::time_point next_retry_{};
};

// Generic external JSON-configured post-STT transcript normalizer & pass-keyword list
// (zero domain/personal terms hardcoded in engine source).
struct TranscriptRule {
    std::regex  pattern;
    std::string replacement;
    bool        has_context = false;
    std::regex  context;
};

class TranscriptPostProcessor {
public:
    bool load_json(const std::string & path, std::string * err = nullptr);
    bool empty() const noexcept { return rules_.empty() && pass_keywords_.empty(); }

    std::string normalize(const std::string & text) const;
    bool matches_pass_keyword(const std::string & text) const;

private:
    std::vector<TranscriptRule> rules_;
    std::vector<std::regex>     pass_keywords_;
};

struct ChatterGateContext {
    bool                      has_wake_context    = false; // True when caller supplies live wake metadata
    float                     wake_peak           = 0.0f;  // Latest wake probability (0 if unknown / follow-up)
    bool                      wake_verified_owner = false; // True if Speaker-ID matched an enrolled household speaker on the wake
    bool                      speaker_blocked     = false; // True if Speaker-ID matched a blocked self/TTS voice on the utterance
    bool                      asr_has_confidence  = false; // True when ASR confidence score is populated
    float                     asr_avg_logprob     = 0.0f;  // Mean token log-probability (closer to 0 = higher confidence)
    float                     audio_snr_db        = 20.0f; // Estimated waveform SNR (P90 - P10 dB)
    bool                      in_followup_window  = false; // True during zero-wake conversational follow-up window
    std::string               speaker;                     // Optional current speaker label for multi-turn rhythm
    int                       over_agent          = -1;    // -1=unknown, 0=false, 1=true (barge-in over assistant)
    std::vector<SidechatTurn> history;                     // Recent conversation turns for two-tower Sidechat context
};

// Returns true ONLY when an enrolled owner wake may skip Stage-2 phonetic STT/LLR confirmation:
// - Strong Stage-1 wake (wake_prob >= strong_thresh, e.g. 0.62), OR
// - Active external playback barge-in (playback_on), OR
// - No fast phonetic STT backend is available (fail-open to speaker verification).
// Weak non-playback owner wakes (< strong_thresh) MUST run Stage-2 phonetic confirmation so owner
// conversation homophones ("jealous", etc.) cannot trigger false wakes.
inline bool allow_owner_wake_without_phonetic_confirm(
    float wake_prob,
    float strong_thresh,
    bool  owner_ok,
    bool  playback_on,
    bool  has_phonetic_stt) noexcept {
    if (!owner_ok) return false;
    if (playback_on) return true;
    if (!has_phonetic_stt) return true;
    return wake_prob >= strong_thresh;
}

// Fail-open post-STT chatter gate (e.g. TV/room background speech filter) speaking JSONL over stdin/stdout:
//   stdin:  {"text":"..."}\n
//   stdout: {"decision":"ignore|respond","respond":0.05,"open":0.02,"ms":4.2}\n
class ChatterGate {
public:
    struct Config {
        std::string              native_model_path; // Optional native C++20 Sidechat GGUF (zero Python!)
        SidechatAgent            agent;
        int                      cpu_threads              = 4;
        std::vector<std::string> argv;              // Optional external JSONL worker fallback
        float                    drop_below               = 0.15f;
        float                    open_below               = 0.15f;
        float                    weak_wake_drop_below     = 0.35f; // Stricter bar on weak unverified wakes
        float                    weak_wake_min_logprob    = -0.95f; // Drop garbled low-conf ASR on weak unverified wakes
        size_t                   max_keyword_bypass_words = 10;    // Never keyword-bypass long monologues
        int                      timeout_ms               = 500;
        std::string              wake_events_path;
        float                    strong_wake_peak         = 0.62f;
        double                   wake_window_s            = 15.0;
    };

    explicit ChatterGate(Config cfg);
    ~ChatterGate();

    ChatterGate(const ChatterGate &) = delete;
    ChatterGate & operator=(const ChatterGate &) = delete;

    bool start();
    void stop();

    // Returns (kept_text_or_empty, short_log_note). Always fails open to input text on any error/timeout.
    std::pair<std::string, std::string> check(
        const std::string &             text,
        const TranscriptPostProcessor * rules = nullptr,
        const ChatterGateContext &      ctx   = {});

private:
    bool spawn_locked();
    void kill_locked();
    bool check_recent_strong_wake(float & out_peak) const;

    Config                         cfg_;
    std::unique_ptr<SidechatModel> native_model_;
    std::mutex                     mu_;
    int                            pid_    = -1;
    int        fd_in_  = -1;
    int        fd_out_ = -1;
    std::chrono::steady_clock::time_point next_retry_{};
};

} // namespace llama_voice
