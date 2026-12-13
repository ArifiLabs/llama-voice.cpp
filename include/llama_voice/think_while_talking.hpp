#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

namespace llama_voice {

// Audio-runway-paced "Think While Talking" controller with Verdict Guard
// (inspired by Sophon-Realtime v2's 2-slot Anchor + EP architecture, generalized
// to work with any OpenAI-compatible / llama-server local reasoning LLM with 0 VRAM).
struct ThinkWhileTalkingConfig {
    double lead_s                = 0.60; // Hold next Anchor clause while playback runway > lead_s and EP is still thinking
    double hold_max_s            = 12.0; // Max wait for EP </think> once Verdict Guard blocks an early guess
    int    max_fillers           = 1;    // Natural spoken bridge count before hard-waiting for </think>
    int    thought_budget_tokens = 1024;
    int    anchor_clause_tokens  = 48;
    int    max_anchor_clauses    = 10;
};

// Tracks how many seconds of already-emitted PCM audio remain ahead of wall-clock playback,
// so the Anchor can pause silently while the user listens and give the background EP thinker
// free GPU/CPU time before generating the next clause.
class AudioRunwayTracker {
public:
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        has_started_ = false;
    }

    void on_audio_emitted(double duration_s) {
        if (duration_s <= 0.0) return;
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        const auto dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(duration_s));
        if (!has_started_ || buf_end_ < now) {
            buf_end_     = now + dur;
            has_started_ = true;
        } else {
            buf_end_ += dur;
        }
    }

    double runway_s() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_started_) return 0.0;
        const auto now = std::chrono::steady_clock::now();
        if (buf_end_ <= now) return 0.0;
        return std::chrono::duration<double>(buf_end_ - now).count();
    }

private:
    mutable std::mutex                    mu_;
    bool                                  has_started_ = false;
    std::chrono::steady_clock::time_point buf_end_{};
};

// Thread-safe live reasoning buffer shared between the background EP thinker (slot 1)
// and the foreground speaking Anchor (slot 0).
class ParallelThoughtState {
public:
    void append_thought(const std::string & delta) {
        if (delta.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        thought_ += delta;
        ++chunks_;
    }

    void set_final_answer(const std::string & answer) {
        std::lock_guard<std::mutex> lk(mu_);
        final_answer_ = answer;
    }

    void mark_done() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_ = true;
        }
        cv_.notify_all();
    }

    bool is_done() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_;
    }

    std::string thought_snapshot(size_t max_tail_chars = 900) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (thought_.size() <= max_tail_chars) return thought_;
        return thought_.substr(thought_.size() - max_tail_chars);
    }

    std::string final_answer() const {
        std::lock_guard<std::mutex> lk(mu_);
        return final_answer_;
    }

    size_t chunk_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return chunks_;
    }

    bool wait_done(double max_wait_s, const std::atomic<bool> & cancel) const {
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(std::max(0.0, max_wait_s)));
        std::unique_lock<std::mutex> lk(mu_);
        while (!done_ && !cancel.load()) {
            if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
                break;
            }
        }
        return done_;
    }

private:
    mutable std::mutex      mu_;
    mutable std::condition_variable cv_;
    std::string             thought_;
    std::string             final_answer_;
    size_t                  chunks_ = 0;
    bool                    done_   = false;
};

class ThinkWhileTalking {
public:
    // Verdict / Conclusion Guard: returns true when a candidate spoken clause tries to
    // commit to a verdict ("yes", "no", "valid", "true"), a final conclusion ("answer is"),
    // or a specific number/quantity before background reasoning has finished.
    static bool contains_early_verdict(const std::string & clause) {
        if (clause.empty()) return false;
        std::string low;
        low.reserve(clause.size());
        for (unsigned char c : clause) {
            if (std::isdigit(c)) return true; // numeric commitment before reasoning finishes
            low.push_back(static_cast<char>(std::tolower(c)));
        }

        // 1. Explicit conclusion markers anywhere in the clause
        static const char * const kConclusionMarkers[] = {
            "answer is", "result is", "conclusion is", "total is",
            "comes out to", "works out to", "equals ",
            "is valid", "is invalid", "not valid", "is not valid",
            "does follow", "does not follow", "doesn't follow",
            "is true", "is false", "is correct", "is incorrect",
        };
        for (const char * m : kConclusionMarkers) {
            if (low.find(m) != std::string::npos) return true;
        }

        // 2. Leading bare verdict word (ignoring leading whitespace/punctuation)
        size_t p = 0;
        while (p < low.size() && !std::isalnum(static_cast<unsigned char>(low[p]))) ++p;
        size_t e = p;
        while (e < low.size() && std::isalnum(static_cast<unsigned char>(low[e]))) ++e;
        if (e > p) {
            const std::string first_word = low.substr(p, e - p);
            static const char * const kLeadingVerdicts[] = {
                "yes", "no", "yeah", "nope", "true", "false",
                "valid", "invalid", "correct", "incorrect",
                "definitely", "certainly", "absolutely", "exactly",
            };
            for (const char * v : kLeadingVerdicts) {
                if (first_word == v) return true;
            }
        }

        // 3. Standalone spelled-out number words (quantity/count verdicts)
        static const char * const kNumberWords[] = {
            "zero", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "hundred", "thousand", "million",
        };
        size_t i = 0;
        while (i < low.size()) {
            while (i < low.size() && !std::isalnum(static_cast<unsigned char>(low[i]))) ++i;
            size_t j = i;
            while (j < low.size() && std::isalnum(static_cast<unsigned char>(low[j]))) ++j;
            if (j > i) {
                const std::string w = low.substr(i, j - i);
                for (const char * nw : kNumberWords) {
                    if (w == nw) return true;
                }
            }
            i = j;
        }
        return false;
    }

    static std::string select_verdict_hold_bridge(size_t idx) {
        static const char * const kHoldBridges[] = {
            "Hold on, let me double-check the exact answer.",
            "One second while I verify that.",
        };
        return kHoldBridges[idx % 2u];
    }

    // Build a compact, model-agnostic steering prompt for Anchor (slot 0) incorporating
    // the latest live partial thought snapshot from EP (slot 1).
    static std::string build_anchor_steering_prompt(const std::string & base_system,
                                                    const std::string & partial_thought,
                                                    bool                thought_done,
                                                    const std::string & final_ep_answer,
                                                    const std::string & already_said) {
        std::string s = base_system.empty()
            ? std::string("You are a concise spoken voice assistant talking naturally out loud.")
            : base_system;
        s += "\n[Live Reasoning Context]\n";
        if (!thought_done) {
            s += "Background reasoning is still in progress. Speak ONLY one short natural conversational sentence "
                 "framing the approach or walking through what you know so far. Do NOT guess a final number or yes/no verdict yet.\n";
            if (!partial_thought.empty()) {
                s += "Partial thoughts so far: " + partial_thought + "\n";
            }
        } else {
            s += "Background reasoning is COMPLETE. Deliver the clear, direct spoken answer in 1 to 2 natural sentences, "
                 "continuing seamlessly without repeating what you already said.\n";
            if (!final_ep_answer.empty()) {
                s += "Verified answer: " + final_ep_answer + "\n";
            } else if (!partial_thought.empty()) {
                s += "Completed reasoning: " + partial_thought + "\n";
            }
        }
        if (!already_said.empty()) {
            s += "Already spoken aloud to user: \"" + already_said + "\"\nContinue naturally from here without repeating it.";
        }
        return s;
    }
};

} // namespace llama_voice
