#pragma once

#include "llama_voice/voice_directives.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

namespace llama_voice {

struct SpokenClauseSpan {
    std::string text;
    double      start_ms = 0.0;
    double      end_ms   = 0.0;
};

struct BargeInTruncation {
    std::string spoken_text;
    std::string unspoken_text;
    double      played_ms      = 0.0;
    double      total_audio_ms = 0.0;
    bool        truncated      = false;
};

// Tracks streamed TTS clause timelines so barge-in cancellations can trim assistant
// conversation history down to the exact words the user actually heard (zero VRAM).
class BargeInTracker {
public:
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        spans_.clear();
        full_text_.clear();
        playback_started_ = false;
        total_audio_ms_   = 0.0;
    }

    void mark_playback_started() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!playback_started_) {
            playback_started_ = true;
            playback_t0_      = std::chrono::steady_clock::now();
        }
    }

    void record_clause(const std::string & raw_clause, double start_ms, double end_ms) {
        const std::string clean = trim_ws(VoiceDirectives::strip_directives(raw_clause));
        std::lock_guard<std::mutex> lk(mu_);
        if (end_ms > total_audio_ms_) total_audio_ms_ = end_ms;
        if (!clean.empty()) {
            spans_.push_back(SpokenClauseSpan{clean, std::max(0.0, start_ms), std::max(start_ms, end_ms)});
        }
    }

    void set_full_text(const std::string & raw_full_text) {
        const std::string clean = trim_ws(VoiceDirectives::strip_directives(raw_full_text));
        std::lock_guard<std::mutex> lk(mu_);
        full_text_ = clean;
    }

    double estimated_played_ms() const {
        std::lock_guard<std::mutex> lk(mu_);
        return estimated_played_ms_locked();
    }

    double total_audio_ms() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_audio_ms_;
    }

    // Compute heard-words-only truncation. If override_played_ms >= 0, uses that exact
    // client-reported playback position; otherwise uses wall-clock elapsed time since audio start.
    BargeInTruncation compute_truncation(double override_played_ms = -1.0) const {
        std::lock_guard<std::mutex> lk(mu_);
        BargeInTruncation out;
        out.total_audio_ms = total_audio_ms_;
        const double raw_played = (override_played_ms >= 0.0)
            ? override_played_ms
            : estimated_played_ms_locked();
        out.played_ms = (total_audio_ms_ > 0.0)
            ? std::clamp(raw_played, 0.0, total_audio_ms_)
            : 0.0;

        std::string spoken;
        std::string unspoken;
        auto append_piece = [](std::string & dst, const std::string & piece) {
            if (piece.empty()) return;
            if (!dst.empty()) dst.push_back(' ');
            dst += piece;
        };

        std::string all_recorded;
        for (const auto & sp : spans_) {
            append_piece(all_recorded, sp.text);
            if (out.played_ms >= sp.end_ms - 1e-3) {
                append_piece(spoken, sp.text);
            } else if (out.played_ms <= sp.start_ms + 1e-3) {
                append_piece(unspoken, sp.text);
            } else {
                const double dur  = std::max(1.0, sp.end_ms - sp.start_ms);
                const double frac = std::clamp((out.played_ms - sp.start_ms) / dur, 0.0, 1.0);
                std::string head, tail;
                split_clause_at_fraction(sp.text, frac, head, tail);
                append_piece(spoken, head);
                append_piece(unspoken, tail);
            }
        }

        // If full_text_ contains unsynthesized trailing text beyond the clauses recorded so far,
        // append that unsynthesized tail to unspoken_text so callers know the reply was cut short.
        if (!full_text_.empty() && full_text_.size() > all_recorded.size()) {
            std::string extra;
            if (all_recorded.empty()) {
                extra = full_text_;
            } else if (full_text_.rfind(all_recorded, 0) == 0) {
                extra = trim_ws(full_text_.substr(all_recorded.size()));
            } else {
                const size_t n_rec_words = split_words(all_recorded).size();
                const auto all_w = split_words(full_text_);
                if (all_w.size() > n_rec_words) {
                    for (size_t i = n_rec_words; i < all_w.size(); ++i) {
                        append_piece(extra, all_w[i]);
                    }
                }
            }
            append_piece(unspoken, extra);
        }

        out.spoken_text   = std::move(spoken);
        out.unspoken_text = std::move(unspoken);
        out.truncated     = !out.unspoken_text.empty() ||
                            (total_audio_ms_ > 0.0 && out.played_ms + 15.0 < total_audio_ms_);
        return out;
    }

private:
    double estimated_played_ms_locked() const {
        if (!playback_started_ || total_audio_ms_ <= 0.0) return 0.0;
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - playback_t0_).count();
        return std::clamp(elapsed, 0.0, total_audio_ms_);
    }

    static std::string trim_ws(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    static std::vector<std::string> split_words(const std::string & s) {
        std::vector<std::string> words;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
            const size_t start = i;
            while (i < s.size() && s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
            if (i > start) words.push_back(s.substr(start, i - start));
        }
        return words;
    }

    static size_t word_weight(const std::string & w) {
        // Weight each word roughly by syllable/character length plus inter-word pause cost
        size_t chars = 0;
        for (unsigned char c : w) {
            if ((c & 0xC0u) != 0x80u) ++chars; // UTF-8 codepoints
        }
        size_t bonus = 1;
        if (!w.empty()) {
            const char last = w.back();
            if (last == ',' || last == ';' || last == ':') bonus += 2;
            else if (last == '.' || last == '!' || last == '?') bonus += 3;
        }
        return std::max<size_t>(2, chars) + bonus;
    }

    static void split_clause_at_fraction(
        const std::string & text,
        double              frac,
        std::string &       head_out,
        std::string &       tail_out) {
        head_out.clear();
        tail_out.clear();
        const auto words = split_words(text);
        if (words.empty()) return;

        size_t total_w = 0;
        for (const auto & w : words) total_w += word_weight(w);
        const double target = std::clamp(frac, 0.0, 1.0) * static_cast<double>(total_w);

        size_t keep = 0;
        size_t acc  = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const size_t ww = word_weight(words[i]);
            // Count a word as heard if at least 60% of its span elapsed before barge-in
            if (static_cast<double>(acc) + 0.60 * static_cast<double>(ww) <= target) {
                acc += ww;
                keep = i + 1;
            } else {
                break;
            }
        }
        for (size_t i = 0; i < keep; ++i) {
            if (i) head_out.push_back(' ');
            head_out += words[i];
        }
        for (size_t i = keep; i < words.size(); ++i) {
            if (i > keep) tail_out.push_back(' ');
            tail_out += words[i];
        }
    }

    mutable std::mutex                    mu_;
    std::vector<SpokenClauseSpan>         spans_;
    std::string                           full_text_;
    bool                                  playback_started_ = false;
    std::chrono::steady_clock::time_point playback_t0_;
    double                                total_audio_ms_   = 0.0;
};

} // namespace llama_voice
