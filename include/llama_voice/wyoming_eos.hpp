#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>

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
    kSrotaSpeechEnded = 5,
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
        live_chunks_               = 0;
        live_speech_chunks_        = 0;
        preroll_chunks_remaining_  = 0;
        has_preroll_command_       = false;
        armed_only_by_preroll_     = false;
        pre_speech_chunks_         = 0;
        pre_saw_start_             = false;
        pre_reset_sil_             = 0;
        cmd_chunks_                = 0;
        trailing_sil_chunks_       = 0;
        rearm_speech_chunks_       = 0;
        smart_peek_done_for_pause_ = false;
        active_eos_silence_chunks_ = eos_silence_chunks_;
    }

    // Inform the tracker when a wake-handoff pre-roll is prepended to the first Wyoming ASR chunk:
    // - preroll_chunks: number of hop_ms (32 ms) VAD frames belonging to the prepended pre-roll.
    // - has_preroll_command: true only when the pre-roll already contains a verified/long one-breath
    //   command (>= 900 ms or VAD-SPOTTER transcript); false for short wake-tail handoff pre-rolls
    //   (e.g. 510 ms) so wake-tail speech never triggers premature smart-eos / eos before live speech.
    void set_wake_preroll_info(int preroll_chunks, bool has_preroll_command) {
        preroll_chunks_remaining_ = std::max(0, preroll_chunks);
        has_preroll_command_      = has_preroll_command;
        armed_only_by_preroll_    = false;
        live_chunks_              = 0;
        live_speech_chunks_       = 0;
    }

    WyomingEosDecision feed_prob(float prob) {
        if (finished_) return decision_;
        const bool is_preroll = (preroll_chunks_remaining_ > 0);
        if (is_preroll) {
            --preroll_chunks_remaining_;
        } else {
            ++live_chunks_;
        }
        ++total_chunks_;

        if (!in_command_) {
            // Schmitt-trigger pre-speech hysteresis (INC-033):
            // - Frames >= continue_threshold accumulate toward min_speech_chunks (including soft
            //   far-field onset frames before the peak, capped at min_speech_chunks - 2 before
            //   any >= start_threshold peak so a single click in steady 0.35 hum never false-arms).
            // - Arming strictly requires BOTH >= 1 frame >= start_threshold (pre_saw_start_) AND
            //   >= min_speech_chunks sustained frames (zero false-starts on steady 0.30-0.42 noise
            //   or isolated 1-2 frame room-noise blips).
            if (prob >= cfg_.continue_threshold) {
                if (prob >= cfg_.start_threshold) pre_saw_start_ = true;
                const int pre_cap = pre_saw_start_ ? min_speech_chunks_ : std::max(1, min_speech_chunks_ - 2);
                if (pre_speech_chunks_ < pre_cap) {
                    ++pre_speech_chunks_;
                    if (!is_preroll) ++live_speech_chunks_;
                } else if (!is_preroll && live_speech_chunks_ < pre_speech_chunks_) {
                    ++live_speech_chunks_;
                }
                pre_reset_sil_ = 0;
                if (pre_saw_start_ && pre_speech_chunks_ >= min_speech_chunks_) {
                    in_command_                = true;
                    cmd_chunks_                = pre_speech_chunks_;
                    trailing_sil_chunks_       = 0;
                    rearm_speech_chunks_       = 0;
                    smart_peek_done_for_pause_ = false;
                    active_eos_silence_chunks_ = eos_silence_chunks_;
                    armed_only_by_preroll_     = (live_speech_chunks_ < 3);
                }
            } else if (pre_speech_chunks_ > 0 || pre_saw_start_) {
                ++pre_reset_sil_;
                if (pre_reset_sil_ >= pre_reset_chunks_) {
                    pre_speech_chunks_  = 0;
                    pre_saw_start_      = false;
                    pre_reset_sil_      = 0;
                    live_speech_chunks_ = 0;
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
            if (!is_preroll) {
                ++live_speech_chunks_;
                if (live_speech_chunks_ >= 3) {
                    armed_only_by_preroll_ = false;
                }
            }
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
            if (armed_only_by_preroll_ && !has_preroll_command_) {
                // Speech came only from a short wake-tail pre-roll and the user paused for a breath
                // or chime without speaking yet: disarm back to patient listening instead of cutting
                // off ASR prematurely with wake-tail noise ("Yes.")!
                if (!is_preroll && trailing_sil_chunks_ >= pre_reset_chunks_) {
                    in_command_                = false;
                    armed_only_by_preroll_     = false;
                    pre_speech_chunks_         = 0;
                    pre_saw_start_             = false;
                    pre_reset_sil_             = 0;
                    live_speech_chunks_        = 0;
                    cmd_chunks_                = 0;
                    trailing_sil_chunks_       = 0;
                    rearm_speech_chunks_       = 0;
                    smart_peek_done_for_pause_ = false;
                    active_eos_silence_chunks_ = eos_silence_chunks_;
                }
                return WyomingEosDecision::kContinue;
            }
            const bool live_sil_ok = !armed_only_by_preroll_ || (live_chunks_ >= smart_peek_chunks_);
            if (live_sil_ok && trailing_sil_chunks_ >= active_eos_silence_chunks_ && cmd_chunks_ >= min_command_chunks_) {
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
        if (!cfg_.smart_eos_enabled || finished_ || !in_command_ || smart_peek_done_for_pause_) {
            return false;
        }
        if (armed_only_by_preroll_) {
            if (!has_preroll_command_) return false;
            if (live_chunks_ < smart_peek_chunks_) return false;
        }
        return trailing_sil_chunks_ >= smart_peek_chunks_ &&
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

    // Neural prosodic End-of-Turn (Engine #16 Srota-Turn) gate on Wyoming ASR:
    // Evaluates during trailing silence well before fixed 850/1150 ms timers (default 288 ms)
    // once genuine command speech has occurred. Never fires prematurely on wake-only pre-rolls.
    bool ready_for_srota_eval(int min_sil_ms = 288, int min_cmd_ms = 480) const {
        if (finished_ || !in_command_ || smart_peek_done_for_pause_) return false;
        const int min_sil_chunks = std::max(1, (min_sil_ms + cfg_.hop_ms - 1) / cfg_.hop_ms);
        const int min_cmd_chunks = std::max(min_speech_chunks_ + min_sil_chunks,
                                            (min_cmd_ms + cfg_.hop_ms - 1) / cfg_.hop_ms);
        if (armed_only_by_preroll_) {
            if (!has_preroll_command_) return false;
            if (live_chunks_ < min_sil_chunks) return false;
        } else if (live_speech_chunks_ < 4) {
            return false;
        }
        return trailing_sil_chunks_ >= min_sil_chunks && cmd_chunks_ >= min_cmd_chunks;
    }

    // Combine neural EOT P(EoT) with structural & optional semantic confirmation:
    // - Confident neural EOT (structural_ok && p_eot >= neural_override_thresh) -> neural model
    //   wins cleanly without letting English word-list heuristics hard-veto it.
    // - Uncertain band (fire_thresh <= p_eot < neural_override_thresh): prosody + semantics agree
    //   -> close immediately; otherwise extend fallback patience.
    // - Structural failure (!structural_ok: empty, wake filler, lone single-word fragment, or
    //   trailing continuation punctuation) -> always hold patiently regardless of p_eot.
    // - Strong prosodic hold (p_eot < hold_thresh, mid-thought pause) -> extend fallback timer.
    // - Solo prosody fallback (when streaming STT peek is unavailable): close at p_eot >= solo_fire_thresh.
    WyomingEosDecision on_srota_eot_result(
        float p_eot,
        bool  semantic_checked,
        bool  semantic_complete,
        float fire_thresh            = 0.16f,
        float solo_fire_thresh       = 0.48f,
        float hold_thresh            = 0.10f,
        bool  structural_ok          = true,
        float neural_override_thresh = 1.10f) {
        if (finished_) return decision_;
        if (semantic_checked) {
            smart_peek_done_for_pause_ = true;
            const bool neural_confident_win = structural_ok && (p_eot >= neural_override_thresh);
            if ((structural_ok && semantic_complete && p_eot >= fire_thresh) || neural_confident_win) {
                finished_ = true;
                decision_ = WyomingEosDecision::kSrotaSpeechEnded;
                return decision_;
            }
            if (!structural_ok || !semantic_complete) {
                active_eos_silence_chunks_ = smart_dangling_chunks_;
            }
            return WyomingEosDecision::kContinue;
        }
        if (structural_ok && p_eot >= solo_fire_thresh) {
            finished_ = true;
            decision_ = WyomingEosDecision::kSrotaSpeechEnded;
            return decision_;
        }
        if (p_eot < hold_thresh) {
            active_eos_silence_chunks_ = std::max(active_eos_silence_chunks_, smart_dangling_chunks_);
        }
        return WyomingEosDecision::kContinue;
    }

    // Upgrade a soft uncertain-band hold in the same silence pause once neural P(EoT) climbs
    // past neural_override_thresh (zero extra STT peek needed because structural_ok was verified).
    WyomingEosDecision on_neural_eot_upgrade(
        float p_eot,
        bool  structural_ok,
        float neural_override_thresh) {
        if (finished_ || !in_command_ || !structural_ok) return WyomingEosDecision::kContinue;
        if (p_eot >= neural_override_thresh) {
            finished_ = true;
            decision_ = WyomingEosDecision::kSrotaSpeechEnded;
            return decision_;
        }
        return WyomingEosDecision::kContinue;
    }

    bool               in_command() const { return in_command_; }
    bool               finished() const   { return finished_; }
    WyomingEosDecision decision() const   { return decision_; }
    int                total_ms() const   { return total_chunks_ * cfg_.hop_ms; }
    int                live_ms() const    { return live_chunks_ * cfg_.hop_ms; }
    int                live_speech_ms() const { return live_speech_chunks_ * cfg_.hop_ms; }
    int                command_ms() const { return cmd_chunks_ * cfg_.hop_ms; }
    int                trailing_silence_ms() const { return trailing_sil_chunks_ * cfg_.hop_ms; }
    int                active_eos_silence_ms() const { return active_eos_silence_chunks_ * cfg_.hop_ms; }
    bool               armed_only_by_preroll() const { return armed_only_by_preroll_; }
    bool               has_preroll_command() const { return has_preroll_command_; }
    bool               smart_peek_done_for_pause() const { return smart_peek_done_for_pause_; }

    // True for empty strings or single-word wake-tail / filler artifacts ("Yes.", "Okay.", "Uh.")
    // that must never allow smart-eos to prematurely terminate listening right after a wake pre-roll.
    static bool is_wake_preroll_filler_text(const std::string & text) {
        std::string cleaned;
        cleaned.reserve(text.size());
        bool prev_sp = true;
        for (unsigned char c : text) {
            if (std::isalnum(c) || c >= 0x80) {
                cleaned.push_back(c < 0x80 ? static_cast<char>(std::tolower(c)) : static_cast<char>(c));
                prev_sp = false;
            } else if (!prev_sp && (std::isspace(c) || c == '-' || c == '\'')) {
                cleaned.push_back(' ');
                prev_sp = true;
            }
        }
        while (!cleaned.empty() && cleaned.back() == ' ') cleaned.pop_back();
        if (cleaned.empty()) return true;
        if (cleaned.find(' ') != std::string::npos) return false;
        static const char * const kFillers[] = {
            "yes", "yeah", "yep", "yup", "ok", "okay", "hey", "hi", "huh",
            "uh", "um", "hm", "hmm", "vis", "is", "this", "its", nullptr
        };
        for (size_t i = 0; kFillers[i]; ++i) {
            if (cleaned == kFillers[i]) return true;
        }
        return false;
    }

    static const char * decision_name(WyomingEosDecision d) {
        switch (d) {
            case WyomingEosDecision::kContinue:         return "continue";
            case WyomingEosDecision::kSpeechEnded:      return "server-vad:eos";
            case WyomingEosDecision::kNoSpeechTimeout:  return "server-vad:timeout";
            case WyomingEosDecision::kMaxDuration:      return "server-vad:max-dur";
            case WyomingEosDecision::kSmartSpeechEnded: return "server-vad:smart-eos";
            case WyomingEosDecision::kSrotaSpeechEnded: return "server-vad:srota-eos";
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
    int                live_chunks_               = 0;
    int                live_speech_chunks_        = 0;
    int                preroll_chunks_remaining_  = 0;
    bool               has_preroll_command_       = false;
    bool               armed_only_by_preroll_     = false;
    int                pre_speech_chunks_         = 0;
    bool               pre_saw_start_             = false;
    int                pre_reset_sil_             = 0;
    int                cmd_chunks_                = 0;
    int                trailing_sil_chunks_       = 0;
    int                rearm_speech_chunks_       = 0;
    bool               smart_peek_done_for_pause_ = false;
    int                active_eos_silence_chunks_ = 25;
};

} // namespace llama_voice
