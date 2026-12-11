#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

// LocalAgreement-2 streaming partial transcript stabilizer with 1-word frontier holdback.
// Compares consecutive partial hypotheses from Cohere 2.0 / Moonshine / Whisper:
// words that agree across two consecutive partial windows AND are followed by at least
// `frontier_holdback_words` trailing words become `confirmed_text` (monotonic, never flickers),
// while the active trailing word stays revisable so mid-word prefixes (e.g. "York" -> "Yorkshire")
// never lock prematurely.
struct PartialStabilizerUpdate {
    std::string confirmed_text;    // Monotonic confirmed prefix so far
    std::string newly_confirmed;   // Delta words confirmed on this hop
    std::string tentative_tail;    // Unconfirmed trailing hypothesis (revisable)
    std::string prev_tentative;    // Previous tentative tail when `revised == true`
    std::string full_hypothesis;   // confirmed + tentative
    bool        changed = false;
    bool        revised = false;   // True when tentative tail self-corrected instead of purely extending
    bool        ready_for_prefill = false; // True once >= min_prefill_words confirmed
};

class StreamingSttStabilizer {
public:
    explicit StreamingSttStabilizer(
        size_t min_prefill_words = 3,
        size_t frontier_holdback_words = 1) noexcept
        : min_prefill_words_(min_prefill_words)
        , frontier_holdback_words_(frontier_holdback_words) {}

    void reset() {
        prev_words_.clear();
        confirmed_words_.clear();
        last_full_.clear();
        last_tentative_.clear();
        prefill_dispatched_words_ = 0;
        hop_count_ = 0;
    }

    PartialStabilizerUpdate update(const std::string & hypothesis) {
        PartialStabilizerUpdate out;
        ++hop_count_;
        const auto cur_words = split_words(hypothesis);
        if (cur_words.empty()) {
            out.confirmed_text = join_words(confirmed_words_);
            out.full_hypothesis = out.confirmed_text;
            return out;
        }

        const size_t prev_confirmed_n = confirmed_words_.size();
        const std::string prev_tail_str = last_tentative_;

        // Detect live auto-correction: previous tentative words did not survive as a prefix of the new tail
        if (prev_words_.size() > prev_confirmed_n) {
            const size_t prev_tail_len = prev_words_.size() - prev_confirmed_n;
            bool pure_extension = (cur_words.size() >= prev_confirmed_n + prev_tail_len);
            if (pure_extension) {
                for (size_t i = 0; i < prev_tail_len; ++i) {
                    if (norm_word(prev_words_[prev_confirmed_n + i]) != norm_word(cur_words[prev_confirmed_n + i])) {
                        pure_extension = false;
                        break;
                    }
                }
            }
            if (!pure_extension && !prev_tail_str.empty()) {
                out.revised = true;
                out.prev_tentative = prev_tail_str;
            }
        }

        if (!prev_words_.empty()) {
            // Find longest case-insensitive normalized word prefix matching prev_words_ and cur_words
            const size_t lim = std::min(prev_words_.size(), cur_words.size());
            size_t lcp = 0;
            while (lcp < lim && norm_word(prev_words_[lcp]) == norm_word(cur_words[lcp])) {
                ++lcp;
            }
            // Hold back trailing frontier word(s) so an in-progress word is never locked prematurely
            const size_t safe_cap = (cur_words.size() > frontier_holdback_words_)
                ? (cur_words.size() - frontier_holdback_words_)
                : 0u;
            const size_t safe_lcp = std::min(lcp, safe_cap);
            if (safe_lcp > confirmed_words_.size()) {
                for (size_t i = confirmed_words_.size(); i < safe_lcp; ++i) {
                    confirmed_words_.push_back(cur_words[i]);
                }
            }
        }

        prev_words_ = cur_words;

        out.confirmed_text = join_words(confirmed_words_);
        if (confirmed_words_.size() > prev_confirmed_n) {
            std::vector<std::string> delta(confirmed_words_.begin() + static_cast<ptrdiff_t>(prev_confirmed_n),
                                           confirmed_words_.end());
            out.newly_confirmed = join_words(delta);
        }

        if (cur_words.size() > confirmed_words_.size()) {
            std::vector<std::string> tail(cur_words.begin() + static_cast<ptrdiff_t>(confirmed_words_.size()),
                                          cur_words.end());
            out.tentative_tail = join_words(tail);
        }

        if (!out.confirmed_text.empty() && !out.tentative_tail.empty()) {
            out.full_hypothesis = out.confirmed_text + " " + out.tentative_tail;
        } else if (!out.confirmed_text.empty()) {
            out.full_hypothesis = out.confirmed_text;
        } else {
            out.full_hypothesis = out.tentative_tail;
        }

        out.changed = (out.full_hypothesis != last_full_) || out.revised || !out.newly_confirmed.empty();
        last_full_      = out.full_hypothesis;
        last_tentative_ = out.tentative_tail;

        if (confirmed_words_.size() >= min_prefill_words_ &&
            confirmed_words_.size() >= prefill_dispatched_words_ + 2u) {
            out.ready_for_prefill = true;
            prefill_dispatched_words_ = confirmed_words_.size();
        }
        return out;
    }

    // Flush the remaining tentative frontier at End-of-Speech using the final full-utterance transcript.
    PartialStabilizerUpdate finalize(const std::string & final_text) {
        PartialStabilizerUpdate out;
        const auto final_words = split_words(final_text);
        const size_t prev_confirmed_n = confirmed_words_.size();
        if (!last_tentative_.empty()) {
            const auto prev_tail = split_words(last_tentative_);
            bool same_tail = (final_words.size() == prev_confirmed_n + prev_tail.size());
            if (same_tail) {
                for (size_t i = 0; i < prev_tail.size(); ++i) {
                    if (norm_word(prev_tail[i]) != norm_word(final_words[prev_confirmed_n + i])) {
                        same_tail = false;
                        break;
                    }
                }
            }
            if (!same_tail) {
                out.revised = true;
                out.prev_tentative = last_tentative_;
            }
        }
        confirmed_words_ = final_words;
        prev_words_      = final_words;
        out.confirmed_text = join_words(confirmed_words_);
        if (confirmed_words_.size() > prev_confirmed_n) {
            std::vector<std::string> delta(confirmed_words_.begin() + static_cast<ptrdiff_t>(prev_confirmed_n),
                                           confirmed_words_.end());
            out.newly_confirmed = join_words(delta);
        }
        out.full_hypothesis = out.confirmed_text;
        out.changed = (out.full_hypothesis != last_full_) || !last_tentative_.empty();
        last_full_ = out.full_hypothesis;
        last_tentative_.clear();
        return out;
    }

    size_t confirmed_word_count() const noexcept { return confirmed_words_.size(); }
    size_t frontier_holdback_words() const noexcept { return frontier_holdback_words_; }
    uint64_t hop_count() const noexcept { return hop_count_; }

private:
    static std::vector<std::string> split_words(const std::string & s) {
        std::vector<std::string> res;
        std::istringstream iss(s);
        std::string w;
        while (iss >> w) res.push_back(std::move(w));
        return res;
    }

    static std::string norm_word(const std::string & w) {
        std::string out;
        out.reserve(w.size());
        for (unsigned char c : w) {
            if (std::isalnum(c) || c == '\'') out.push_back(static_cast<char>(std::tolower(c)));
        }
        return out;
    }

    static std::string join_words(const std::vector<std::string> & ws) {
        std::string out;
        for (size_t i = 0; i < ws.size(); ++i) {
            if (i > 0) out.push_back(' ');
            out += ws[i];
        }
        return out;
    }

    size_t                   min_prefill_words_        = 3;
    size_t                   frontier_holdback_words_  = 1;
    std::vector<std::string> prev_words_;
    std::vector<std::string> confirmed_words_;
    std::string              last_full_;
    std::string              last_tentative_;
    size_t                   prefill_dispatched_words_ = 0;
    uint64_t                 hop_count_                = 0;
};

} // namespace llama_voice
