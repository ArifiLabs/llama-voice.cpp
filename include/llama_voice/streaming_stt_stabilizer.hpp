#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

// LocalAgreement-2 streaming partial transcript stabilizer (zero dependencies).
// Compares consecutive partial hypotheses from Cohere 2.0 / Moonshine / Whisper:
// words that agree across two consecutive partial windows become `confirmed_text`
// (monotonic, never flickers), enabling both smooth live captions and safe
// speculative LLM KV prefill before End-of-Speech arrives.
struct PartialStabilizerUpdate {
    std::string confirmed_text;    // Monotonic confirmed prefix so far
    std::string newly_confirmed;   // Delta words confirmed on this hop
    std::string tentative_tail;    // Unconfirmed trailing hypothesis
    std::string full_hypothesis;   // confirmed + tentative
    bool        changed = false;
    bool        ready_for_prefill = false; // True once >= min_prefill_words confirmed
};

class StreamingSttStabilizer {
public:
    explicit StreamingSttStabilizer(size_t min_prefill_words = 3) noexcept
        : min_prefill_words_(min_prefill_words) {}

    void reset() {
        prev_words_.clear();
        confirmed_words_.clear();
        last_full_.clear();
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

        if (!prev_words_.empty()) {
            // Find longest case-insensitive normalized word prefix matching prev_words_ and cur_words
            const size_t lim = std::min(prev_words_.size(), cur_words.size());
            size_t lcp = 0;
            while (lcp < lim && norm_word(prev_words_[lcp]) == norm_word(cur_words[lcp])) {
                ++lcp;
            }
            // Keep at least 1 trailing word tentative unless utterance has >= 2 agreeing words
            if (lcp > confirmed_words_.size()) {
                for (size_t i = confirmed_words_.size(); i < lcp; ++i) {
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

        out.changed = (out.full_hypothesis != last_full_);
        last_full_  = out.full_hypothesis;

        if (confirmed_words_.size() >= min_prefill_words_ &&
            confirmed_words_.size() >= prefill_dispatched_words_ + 2u) {
            out.ready_for_prefill = true;
            prefill_dispatched_words_ = confirmed_words_.size();
        }
        return out;
    }

    size_t confirmed_word_count() const noexcept { return confirmed_words_.size(); }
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
    std::vector<std::string> prev_words_;
    std::vector<std::string> confirmed_words_;
    std::string              last_full_;
    size_t                   prefill_dispatched_words_ = 0;
    uint64_t                 hop_count_                = 0;
};

} // namespace llama_voice
