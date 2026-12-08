#pragma once

#include <algorithm>
#include <cstdint>

namespace llama_voice {

// Server-side neural End-of-Speech (EOS) segmenter for Wyoming ASR streams.
//
// Designed for post-DPDFNet + Silero VAD v5 (32 ms / 512-sample hops at 16 kHz)
// when advertising `requires_external_vad: false` in Wyoming `info`:
//   - Zero wake-word carryover: cleanly reset on every Wyoming `audio-start`.
//   - Schmitt-trigger hysteresis (start_threshold >= continue_threshold): eliminates
//     the inverted 0.2 -> 0.5 dead-zone where moderate room noise triggers command-start
//     and immediately counts down silence to kill the mic.
//   - Patient pre-speech window (default 15.0 s) so users waiting for a wake chime
//     never get cut off before speaking, while rejecting brief wake-tail / cough bursts
//     (< min_speech_ms) cleanly without arming EOS.
//   - Fast natural EOS (default 800 ms trailing silence) with single-click immunity
//     and a 30.0 s hard safety cap.

enum class WyomingEosDecision : int {
    kContinue         = 0,
    kSpeechEnded      = 1,
    kNoSpeechTimeout  = 2,
    kMaxDuration      = 3,
    kSmartSpeechEnded = 4,
};

struct WyomingEosConfig {
    int   hop_ms                = 32;     // Silero VAD v5 window = 512 samples @ 16 kHz
    float start_threshold       = 0.45f;  // Prob required to start a voice command
    float continue_threshold    = 0.27f;  // Lower hysteresis threshold while in command (<= start_threshold)
    int   min_speech_ms         = 160;    // 5 frames (160 ms) to enter command (rejects brief clicks/wake-tail)
    int   pre_reset_ms          = 320;    // 10 frames (320 ms) of silence resets pre-speech counter
    int   min_command_ms        = 896;    // Minimum command span before fallback EOS can fire
    int   eos_silence_ms        = 800;    // Fallback trailing silence after speech to end command
    int   no_speech_timeout_ms  = 15000;  // Patient wait before giving up if user never speaks
    int   max_command_ms        = 30000;  // Hard safety cap once inside a command
    // Adaptive Semantic Smart-EOS: after smart_eos_peek_ms of trailing silence, caller peeks
    // incremental STT once; if semantically complete, close immediately (~320-350 ms faster!);
    // if dangling mid-sentence ("Turn on the..."), extend silence patience to smart_eos_dangling_ms.
    bool  smart_eos_enabled     = false;
    int   smart_eos_peek_ms     = 420;    // 14 frames (448 ms) trailing silence before semantic peek
    int   smart_eos_dangling_ms = 1100;   // Extended trailing silence when peek detects mid-sentence pause
    int   smart_eos_min_cmd_ms  = 608;    // Min command span for Smart-EOS (fits 192ms "Stop." + 416ms silence)
};

class WyomingEosTracker {
public:
    explicit WyomingEosTracker(const WyomingEosConfig & cfg = {}) {
        configure(cfg);
    }

    void configure(const WyomingEosConfig & cfg) {
        cfg_ = cfg;
        if (cfg_.hop_ms <= 0) cfg_.hop_ms = 32;
        cfg_.start_threshold    = std::clamp(cfg_.start_threshold, 0.05f, 0.99f);
        cfg_.continue_threshold = std::clamp(cfg_.continue_threshold, 0.05f, cfg_.start_threshold);
        min_speech_chunks_      = std::max(1, (cfg_.min_speech_ms        + cfg_.hop_ms - 1) / cfg_.hop_ms);
        pre_reset_chunks_       = std::max(1, (cfg_.pre_reset_ms         + cfg_.hop_ms - 1) / cfg_.hop_ms);
        min_command_chunks_     = std::max(1, (cfg_.min_command_ms       + cfg_.hop_ms - 1) / cfg_.hop_ms);
        eos_silence_chunks_     = std::max(1, (cfg_.eos_silence_ms       + cfg_.hop_ms - 1) / cfg_.hop_ms);
        no_speech_chunks_       = std::max(1, (cfg_.no_speech_timeout_ms + cfg_.hop_ms - 1) / cfg_.hop_ms);
        max_command_chunks_     = std::max(1, (cfg_.max_command_ms       + cfg_.hop_ms - 1) / cfg_.hop_ms);
        smart_peek_chunks_      = std::max(1, (cfg_.smart_eos_peek_ms     + cfg_.hop_ms - 1) / cfg_.hop_ms);
        smart_dangling_chunks_  = std::max(eos_silence_chunks_, (cfg_.smart_eos_dangling_ms + cfg_.hop_ms - 1) / cfg_.hop_ms);
        smart_min_cmd_chunks_   = std::max(min_speech_chunks_ + smart_peek_chunks_,
                                           (cfg_.smart_eos_min_cmd_ms + cfg_.hop_ms - 1) / cfg_.hop_ms);
        reset();
    }

    void reset() {
        in_command_                = false;
        finished_                  = false;
        decision_                  = WyomingEosDecision::kContinue;
        total_chunks_              = 0;
        pre_speech_chunks_         = 0;
        pre_reset_sil_             = 0;
        cmd_chunks_                = 0;
        trailing_sil_chunks_       = 0;
        rearm_speech_chunks_       = 0;
        smart_peek_done_for_pause_ = false;
        active_eos_silence_chunks_ = eos_silence_chunks_;
    }

    WyomingEosDecision feed_prob(float prob) {
        if (finished_) return decision_;
        ++total_chunks_;

        if (!in_command_) {
            if (prob >= cfg_.start_threshold) {
                ++pre_speech_chunks_;
                pre_reset_sil_ = 0;
                if (pre_speech_chunks_ >= min_speech_chunks_) {
                    in_command_                = true;
                    cmd_chunks_                = pre_speech_chunks_;
                    trailing_sil_chunks_       = 0;
                    rearm_speech_chunks_       = 0;
                    smart_peek_done_for_pause_ = false;
                    active_eos_silence_chunks_ = eos_silence_chunks_;
                }
            } else if (pre_speech_chunks_ > 0) {
                ++pre_reset_sil_;
                if (pre_reset_sil_ >= pre_reset_chunks_) {
                    pre_speech_chunks_ = 0;
                    pre_reset_sil_     = 0;
                }
            }

            if (!in_command_ && total_chunks_ >= no_speech_chunks_) {
                finished_ = true;
                decision_ = WyomingEosDecision::kNoSpeechTimeout;
                return decision_;
            }
            return WyomingEosDecision::kContinue;
        }

        // Inside an active voice command
        ++cmd_chunks_;
        if (prob >= cfg_.continue_threshold) {
            ++rearm_speech_chunks_;
            // Reset trailing silence on either a strong speech frame (>= start_threshold)
            // or two consecutive soft speech frames (>= continue_threshold, 64 ms),
            // preventing isolated 32 ms clicks from stalling EOS indefinitely.
            if (prob >= cfg_.start_threshold || rearm_speech_chunks_ >= 2) {
                trailing_sil_chunks_       = 0;
                smart_peek_done_for_pause_ = false;
                active_eos_silence_chunks_ = eos_silence_chunks_;
            }
        } else {
            rearm_speech_chunks_ = 0;
            ++trailing_sil_chunks_;
            if (trailing_sil_chunks_ >= active_eos_silence_chunks_ && cmd_chunks_ >= min_command_chunks_) {
                finished_ = true;
                decision_ = WyomingEosDecision::kSpeechEnded;
                return decision_;
            }
        }

        if (cmd_chunks_ >= max_command_chunks_) {
            finished_ = true;
            decision_ = WyomingEosDecision::kMaxDuration;
            return decision_;
        }
        return WyomingEosDecision::kContinue;
    }

    // True once per silence pause when Adaptive Smart-EOS should run a single incremental STT peek.
    bool ready_for_smart_peek() const {
        return cfg_.smart_eos_enabled &&
               !finished_ &&
               in_command_ &&
               !smart_peek_done_for_pause_ &&
               trailing_sil_chunks_ >= smart_peek_chunks_ &&
               cmd_chunks_ >= smart_min_cmd_chunks_;
    }

    // Feed the semantic completeness outcome of the single incremental STT peek.
    // If complete: closes immediately (kSmartSpeechEnded). If dangling: extends silence patience.
    WyomingEosDecision on_smart_peek_result(bool semantically_complete) {
        if (finished_) return decision_;
        smart_peek_done_for_pause_ = true;
        if (semantically_complete) {
            finished_ = true;
            decision_ = WyomingEosDecision::kSmartSpeechEnded;
            return decision_;
        }
        active_eos_silence_chunks_ = smart_dangling_chunks_;
        return WyomingEosDecision::kContinue;
    }

    bool               in_command() const { return in_command_; }
    bool               finished() const   { return finished_; }
    WyomingEosDecision decision() const   { return decision_; }
    int                total_ms() const   { return total_chunks_ * cfg_.hop_ms; }
    int                command_ms() const { return cmd_chunks_ * cfg_.hop_ms; }
    int                active_eos_silence_ms() const { return active_eos_silence_chunks_ * cfg_.hop_ms; }

    static const char * decision_name(WyomingEosDecision d) {
        switch (d) {
            case WyomingEosDecision::kContinue:         return "continue";
            case WyomingEosDecision::kSpeechEnded:      return "server-vad:eos";
            case WyomingEosDecision::kNoSpeechTimeout:  return "server-vad:timeout";
            case WyomingEosDecision::kMaxDuration:      return "server-vad:max-dur";
            case WyomingEosDecision::kSmartSpeechEnded: return "server-vad:smart-eos";
        }
        return "unknown";
    }

private:
    WyomingEosConfig   cfg_;
    int                min_speech_chunks_         = 5;
    int                pre_reset_chunks_          = 10;
    int                min_command_chunks_        = 28;
    int                eos_silence_chunks_        = 25;
    int                no_speech_chunks_          = 469;
    int                max_command_chunks_        = 938;
    int                smart_peek_chunks_         = 14;
    int                smart_dangling_chunks_     = 35;
    int                smart_min_cmd_chunks_      = 19;

    bool               in_command_                = false;
    bool               finished_                  = false;
    WyomingEosDecision decision_                  = WyomingEosDecision::kContinue;
    int                total_chunks_              = 0;
    int                pre_speech_chunks_         = 0;
    int                pre_reset_sil_             = 0;
    int                cmd_chunks_                = 0;
    int                trailing_sil_chunks_       = 0;
    int                rearm_speech_chunks_       = 0;
    bool               smart_peek_done_for_pause_ = false;
    int                active_eos_silence_chunks_ = 25;
};

} // namespace llama_voice
