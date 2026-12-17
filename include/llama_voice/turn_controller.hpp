#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <vector>

namespace llama_voice {

// Style-aware full-duplex turn controller combining:
//   - Qwen Audio LPS-TC style presets (Patient / Balanced / Assertive) + 5-action model
//     (NA, NTT, ITT, BC, BI)
//   - AmphionLive advance_yield windowed noisy-OR barge-in confirmation + speech grace
//     window + FIFO DeferredAudioQueue so real interruptions never clip opening syllables
//     while brief coughs, clicks, or listener backchannels ("yeah", "mm-hmm") never cut off replies.
//
// Zero VRAM, zero external dependencies, <0.01 ms per 32 ms Silero VAD frame.

enum class TurnStyle : uint8_t {
    Patient   = 0, // Generous thinking pause (1100 ms), slower barge-in (352 ms)
    Balanced  = 1, // Everyday assistant default (600 ms silence, 224 ms barge-in)
    Assertive = 2, // Snappy command / banter pacing (380 ms silence, 160 ms barge-in)
};

enum class TurnAction : uint8_t {
    NA  = 0, // No action: stay quiet / keep playing
    NTT = 1, // Normal Turn-Taking: user finished speaking, respond now
    ITT = 2, // Interruptive / Proactive Turn-Taking
    BC  = 3, // Backchannel without taking the floor
    BI  = 4, // Confirmed Barge-In during assistant playback
};

inline const char * turn_style_name(TurnStyle s) noexcept {
    switch (s) {
        case TurnStyle::Patient:   return "patient";
        case TurnStyle::Balanced:  return "balanced";
        case TurnStyle::Assertive: return "assertive";
    }
    return "balanced";
}

inline const char * turn_action_name(TurnAction a) noexcept {
    switch (a) {
        case TurnAction::NA:  return "NA";
        case TurnAction::NTT: return "NTT";
        case TurnAction::ITT: return "ITT";
        case TurnAction::BC:  return "BC";
        case TurnAction::BI:  return "BI";
    }
    return "NA";
}

inline bool parse_turn_style(const std::string & raw, TurnStyle & out) {
    std::string low;
    low.reserve(raw.size());
    for (unsigned char c : raw) {
        if (!std::isspace(c)) low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low == "patient" || low == "relaxed" || low == "dictation") {
        out = TurnStyle::Patient;
        return true;
    }
    if (low == "balanced" || low == "normal" || low == "default") {
        out = TurnStyle::Balanced;
        return true;
    }
    if (low == "assertive" || low == "snappy" || low == "fast") {
        out = TurnStyle::Assertive;
        return true;
    }
    return false;
}

struct TurnControllerConfig {
    TurnStyle style                   = TurnStyle::Balanced;
    double    frame_ms                = 32.0;   // Silero VAD step (512 samples @ 16 kHz)
    double    silence_ms              = 600.0;  // End-of-turn silence duration
    double    min_speech_ms           = 180.0;  // Minimum spoken duration for a valid turn
    double    smart_eos_extend_ms     = 350.0;  // Extra patience when utterance is dangling
    int       yield_window_frames     = 4;      // Sliding noisy-OR window for barge-in score
    float     yield_threshold         = 0.65f;  // Noisy-OR threshold to trigger barge-in
    int       min_user_speech_frames  = 7;      // Sustained user speech frames before BI (7 * 32 = 224 ms)
    int       speech_grace_frames     = 7;      // Grace frames after confirmed speech so crisp "Stop!" fires
    size_t    max_deferred_samples    = 40000;  // Up to 2.5 s @ 16 kHz held FIFO while confirming BI
    float     neural_eot_threshold    = 0.68f;  // Srota-Turn P(EoT) threshold
    float     neural_int_threshold    = 0.52f;  // Srota-Turn P(Interruption vs Backchannel) threshold
    double    neural_min_silence_ms   = 160.0;  // Min post-word silence before neural EoT fires

    static TurnControllerConfig for_style(TurnStyle s) noexcept {
        TurnControllerConfig c;
        c.style = s;
        switch (s) {
            case TurnStyle::Patient:
                c.silence_ms             = 1100.0;
                c.min_speech_ms          = 240.0;
                c.smart_eos_extend_ms    = 500.0;
                c.yield_window_frames    = 5;
                c.yield_threshold        = 0.72f;
                c.min_user_speech_frames = 11; // 352 ms
                c.speech_grace_frames    = 8;  // 256 ms
                c.neural_eot_threshold   = 0.78f;
                c.neural_int_threshold   = 0.62f;
                c.neural_min_silence_ms  = 240.0;
                break;
            case TurnStyle::Balanced:
                c.silence_ms             = 600.0;
                c.min_speech_ms          = 180.0;
                c.smart_eos_extend_ms    = 350.0;
                c.yield_window_frames    = 4;
                c.yield_threshold        = 0.65f;
                c.min_user_speech_frames = 7;  // 224 ms
                c.speech_grace_frames    = 7;  // 224 ms
                c.neural_eot_threshold   = 0.68f;
                c.neural_int_threshold   = 0.52f;
                c.neural_min_silence_ms  = 160.0;
                break;
            case TurnStyle::Assertive:
                c.silence_ms             = 380.0;
                c.min_speech_ms          = 140.0;
                c.smart_eos_extend_ms    = 250.0;
                c.yield_window_frames    = 3;
                c.yield_threshold        = 0.58f;
                c.min_user_speech_frames = 5;  // 160 ms
                c.speech_grace_frames    = 6;  // 192 ms
                c.neural_eot_threshold   = 0.58f;
                c.neural_int_threshold   = 0.44f;
                c.neural_min_silence_ms  = 100.0;
                break;
        }
        return c;
    }
};

// Bounded FIFO PCM buffer inspired by AmphionLive's DeferredListening.
// Retains incoming microphone samples captured while barge-in is confirming or playback
// is yielding, then replays them in exact FIFO order once barge-in fires so opening words
// are never clipped.
class DeferredAudioQueue {
public:
    explicit DeferredAudioQueue(size_t max_samples = 40000) noexcept
        : max_samples_(max_samples) {}

    void set_max_samples(size_t max_samples) noexcept {
        max_samples_ = max_samples;
        trim_to_cap();
    }

    void push(std::span<const float> pcm) {
        if (pcm.empty() || max_samples_ == 0) return;
        buf_.insert(buf_.end(), pcm.begin(), pcm.end());
        total_deferred_samples_ += pcm.size();
        trim_to_cap();
    }

    void drain_into(std::vector<float> & dst) {
        if (buf_.empty()) return;
        dst.insert(dst.end(), buf_.begin(), buf_.end());
        total_replayed_samples_ += buf_.size();
        buf_.clear();
    }

    void discard() noexcept {
        buf_.clear();
    }

    bool empty() const noexcept { return buf_.empty(); }
    size_t size() const noexcept { return buf_.size(); }
    uint64_t total_deferred_samples() const noexcept { return total_deferred_samples_; }
    uint64_t total_replayed_samples() const noexcept { return total_replayed_samples_; }

private:
    void trim_to_cap() noexcept {
        if (buf_.size() > max_samples_) {
            buf_.erase(buf_.begin(), buf_.end() - static_cast<std::ptrdiff_t>(max_samples_));
        }
    }

    size_t             max_samples_            = 40000;
    std::vector<float> buf_;
    uint64_t           total_deferred_samples_ = 0;
    uint64_t           total_replayed_samples_ = 0;
};

struct BargeInStepResult {
    TurnAction action       = TurnAction::NA;
    float      yield_score  = 0.0f; // Windowed noisy-OR probability in [0, 1]
    bool       holding      = false; // True while speech detected & waiting to confirm BI
    bool       fired        = false; // True on exact frame BI triggers
};

struct NeuralTurnDecision {
    TurnAction action                    = TurnAction::NA;
    float      p_eot                     = 0.0f;
    float      p_eot_200ms               = 0.0f;
    float      p_int                     = 0.0f;
    bool       fire_barge_in             = false;
    bool       is_backchannel            = false;
    bool       fire_end_of_turn          = false;
    bool       speculative_prefill_ready = false;
    bool       eager_end_of_turn         = false; // Fish-ATD-style revocable early draft trigger
    bool       user_resumed              = false; // User resumed speaking after eager_end_of_turn
};

class TurnController {
public:
    explicit TurnController(TurnControllerConfig cfg = TurnControllerConfig::for_style(TurnStyle::Balanced))
        : cfg_(cfg), deferred_(cfg.max_deferred_samples) {}

    const TurnControllerConfig & config() const noexcept { return cfg_; }

    void set_config(const TurnControllerConfig & cfg) {
        cfg_ = cfg;
        deferred_.set_max_samples(cfg.max_deferred_samples);
        while (static_cast<int>(recent_probs_.size()) > std::max(1, cfg_.yield_window_frames)) {
            recent_probs_.pop_front();
        }
    }

    void set_style(TurnStyle s) {
        set_config(TurnControllerConfig::for_style(s));
    }

    void on_response_started() noexcept {
        ++response_id_;
        reset_barge_in_state();
    }

    void on_response_finished() noexcept {
        reset_barge_in_state();
        eager_armed_ = false;
        deferred_.discard();
    }

    void reset_barge_in_state() noexcept {
        recent_probs_.clear();
        user_speech_run_       = 0;
        last_confirmed_rid_    = 0;
        last_confirmed_frame_  = -1;
        yield_pending_         = false;
    }

    // Faithful C++20 adaptation of AmphionLive's advance_yield():
    //   - Computes windowed noisy-OR score = 1 - prod(1 - p_i) across recent frames while assistant is speaking.
    //   - Requires sustained user_speech_run >= min_user_speech_frames to confirm BI, filtering out
    //     transient coughs, clicks, and brief listener backchannels ("yeah", "mm-hmm").
    //   - Preserves a short speech_grace_frames window after confirmed speech so crisp 1-word
    //     interruptions ("Stop!", "Wait!") still fire if their score peaks right as the word ends.
    BargeInStepResult advance_barge_in(
        float speech_prob,
        bool  assistant_speaking,
        bool  user_vad_active,
        bool  consumed = false) {
        BargeInStepResult res;
        ++frame_idx_;

        const float p = std::clamp(speech_prob, 0.0f, 1.0f);
        if (!assistant_speaking || consumed) {
            reset_barge_in_state();
            return res;
        }

        if (user_vad_active) {
            ++user_speech_run_;
        } else {
            user_speech_run_ = 0;
        }

        recent_probs_.push_back(p);
        const int win = std::max(1, cfg_.yield_window_frames);
        while (static_cast<int>(recent_probs_.size()) > win) {
            recent_probs_.pop_front();
        }

        float keep = 1.0f;
        for (float rp : recent_probs_) {
            keep *= (1.0f - rp);
        }
        const float score = 1.0f - keep;
        res.yield_score = score;

        bool fires = !recent_probs_.empty() && score >= cfg_.yield_threshold;
        if (cfg_.min_user_speech_frames > 0) {
            bool confirmed = (user_speech_run_ >= cfg_.min_user_speech_frames);
            if (cfg_.speech_grace_frames > 0) {
                if (confirmed) {
                    last_confirmed_rid_   = response_id_;
                    last_confirmed_frame_ = frame_idx_;
                } else if (fires && last_confirmed_rid_ == response_id_ &&
                           last_confirmed_frame_ >= 0 &&
                           frame_idx_ > last_confirmed_frame_ &&
                           (frame_idx_ - last_confirmed_frame_) <= cfg_.speech_grace_frames) {
                    confirmed = true;
                }
            }

            if (fires || yield_pending_) {
                if (confirmed) {
                    fires          = true;
                    yield_pending_ = false;
                } else {
                    if (fires) ++yields_held_;
                    fires          = false;
                    yield_pending_ = (user_speech_run_ > 0);
                }
            }
        }

        if (fires) {
            res.fired  = true;
            res.action = TurnAction::BI;
            ++barge_ins_fired_;
            reset_barge_in_state();
        } else {
            res.holding = (user_speech_run_ > 0 || yield_pending_);
            res.action  = TurnAction::NA;
        }
        return res;
    }

    // Neural stereo turn-taking decision powered by Engine #16 (Srota-Turn).
    // Distinguishes real barge-in (BI) from listener backchannels ("mm-hm" -> BC)
    // and fires prosody-aware End-of-Turn (NTT) without cutting off mid-thought pauses.
    NeuralTurnDecision observe_neural_turn(
        float  p_eot,
        float  p_int,
        bool   assistant_speaking,
        bool   user_vad_active,
        bool   user_has_spoken,
        double silence_ms) {
        NeuralTurnDecision d;
        d.p_eot = std::clamp(p_eot, 0.0f, 1.0f);
        d.p_int = std::clamp(p_int, 0.0f, 1.0f);

        if (assistant_speaking) {
            if (user_vad_active) {
                if (d.p_int >= cfg_.neural_int_threshold) {
                    d.action        = TurnAction::BI;
                    d.fire_barge_in = true;
                    ++barge_ins_fired_;
                    reset_barge_in_state();
                } else {
                    d.action         = TurnAction::BC;
                    d.is_backchannel = true;
                    ++backchannels_ignored_;
                }
            }
            return d;
        }

        if (user_has_spoken) {
            const float pre_thr = std::max(0.35f, cfg_.neural_eot_threshold - 0.14f);
            d.speculative_prefill_ready = (d.p_eot >= pre_thr);
            if (silence_ms >= cfg_.neural_min_silence_ms && d.p_eot >= cfg_.neural_eot_threshold) {
                d.action           = TurnAction::NTT;
                d.fire_end_of_turn = true;
                ++neural_eots_fired_;
            }
        }
        return d;
    }

    // Revocable 3-stage End-of-Turn controller powered by Engine #24 (Inworld SAVA, 0 MiB VRAM).
    // Uses SAVA's multi-horizon EOT (0 ms + 200 ms) to implement the revocable eager-draft contract:
    //   1. eager_end_of_turn: arms early silent LLM prefill / draft while user pauses near turn end
    //   2. user_resumed:      revokes the silent draft cleanly if user resumes speaking
    //   3. fire_end_of_turn:  commits playback when turn_0ms confirms completion
    NeuralTurnDecision observe_sava_turn(
        float  speech_prob,
        float  p_eot_0ms,
        float  p_eot_200ms,
        bool   assistant_speaking,
        bool   user_has_spoken,
        double silence_ms) {
        NeuralTurnDecision d;
        d.p_eot       = std::clamp(p_eot_0ms, 0.0f, 1.0f);
        d.p_eot_200ms = std::clamp(p_eot_200ms, 0.0f, 1.0f);

        if (assistant_speaking || !user_has_spoken) {
            eager_armed_ = false;
            return d;
        }

        const bool speaking = (speech_prob >= 0.5f);
        if (speaking) {
            if (eager_armed_) {
                d.user_resumed = true;
                eager_armed_   = false;
                ++eager_drafts_revoked_;
            }
            return d;
        }

        const float eager_thr = std::max(0.45f, cfg_.neural_eot_threshold - 0.18f);
        const float commit_thr = cfg_.neural_eot_threshold;
        if (silence_ms >= cfg_.neural_min_silence_ms && d.p_eot >= commit_thr) {
            d.action                    = TurnAction::NTT;
            d.fire_end_of_turn          = true;
            d.speculative_prefill_ready = true;
            eager_armed_                = false;
            ++neural_eots_fired_;
            return d;
        }

        if (!eager_armed_ && silence_ms >= 80.0 &&
            (d.p_eot_200ms >= eager_thr || d.p_eot >= eager_thr)) {
            d.eager_end_of_turn         = true;
            d.speculative_prefill_ready = true;
            eager_armed_                = true;
            ++eager_drafts_armed_;
        } else if (eager_armed_) {
            d.speculative_prefill_ready = true;
        }
        return d;
    }

    bool eager_draft_armed() const noexcept { return eager_armed_; }
    uint64_t eager_drafts_armed() const noexcept { return eager_drafts_armed_; }
    uint64_t eager_drafts_revoked() const noexcept { return eager_drafts_revoked_; }

    DeferredAudioQueue & deferred() noexcept { return deferred_; }
    const DeferredAudioQueue & deferred() const noexcept { return deferred_; }

    uint64_t yields_held() const noexcept { return yields_held_; }
    uint64_t barge_ins_fired() const noexcept { return barge_ins_fired_; }
    uint64_t backchannels_ignored() const noexcept { return backchannels_ignored_; }
    uint64_t neural_eots_fired() const noexcept { return neural_eots_fired_; }
    int user_speech_run() const noexcept { return user_speech_run_; }

private:
    TurnControllerConfig cfg_;
    DeferredAudioQueue   deferred_;
    std::deque<float>    recent_probs_;
    uint64_t             response_id_          = 1;
    int64_t              frame_idx_            = 0;
    int                  user_speech_run_      = 0;
    uint64_t             last_confirmed_rid_   = 0;
    int64_t              last_confirmed_frame_ = -1;
    bool                 yield_pending_        = false;
    uint64_t             yields_held_          = 0;
    uint64_t             barge_ins_fired_      = 0;
    uint64_t             backchannels_ignored_ = 0;
    uint64_t             neural_eots_fired_    = 0;
    bool                 eager_armed_          = false;
    uint64_t             eager_drafts_armed_   = 0;
    uint64_t             eager_drafts_revoked_ = 0;
};

} // namespace llama_voice
