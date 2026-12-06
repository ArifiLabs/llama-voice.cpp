#pragma once

#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace llama_voice {

struct StreamChunkerConfig {
    // Flush the very first spoken clause early for minimal Time-To-First-Audio (TTFA).
    size_t first_sentence_min_chars = 28;
    size_t first_clause_min_chars   = 56;
    // Buffer subsequent sentences for smooth multi-clause prosody.
    size_t next_sentence_min_chars  = 140;
    // Split very long non-streaming text into natural sentence chunks.
    size_t max_oneshot_chars        = 200;
};

class StreamChunker {
public:
    static bool has_speech_chars(const std::string & s) {
        for (unsigned char c : s) {
            if (std::isalnum(c)) return true;
        }
        return false;
    }

    static std::string trim(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    // Attempt to extract one ready clause from `pending` (mutating `pending` to keep the remainder).
    // Returns empty string if more text should be buffered.
    static std::string pop_ready_clause(
        std::string &               pending,
        bool                        first_chunk,
        const StreamChunkerConfig & cfg = {}) {
        const size_t min_sent = first_chunk ? cfg.first_sentence_min_chars : cfg.next_sentence_min_chars;

        auto find_sentence_cut = [&](size_t min_pos) -> size_t {
            if (pending.size() < min_pos) return std::string::npos;
            for (size_t i = pending.size(); i-- > min_pos; ) {
                const char prev = pending[i - 1];
                const char cur  = pending[i];
                if (prev == '\n') return i;
                if ((prev == '.' || prev == '!' || prev == '?') &&
                    std::isspace(static_cast<unsigned char>(cur))) {
                    // Guard against decimals like "3.5 " (prev is '.' preceded by digit and followed by digit)
                    if (prev == '.' && i >= 2 && std::isdigit(static_cast<unsigned char>(pending[i - 2])) &&
                        i + 1 < pending.size() && std::isdigit(static_cast<unsigned char>(pending[i + 1]))) {
                        continue;
                    }
                    return i;
                }
            }
            // Also allow immediate flush when pending ends right on a sentence terminator (e.g., end of a chunk)
            if (pending.size() >= min_pos) {
                const char last = pending.back();
                if (last == '!' || last == '?' || last == '\n') {
                    return pending.size();
                }
                if (last == '.' && pending.size() >= 2 &&
                    !std::isdigit(static_cast<unsigned char>(pending[pending.size() - 2]))) {
                    return pending.size();
                }
            }
            return std::string::npos;
        };

        size_t cut = find_sentence_cut(min_sent);

        // For the very first chunk only, also allow flushing on a strong clause break (';' or ':') once long enough
        if (cut == std::string::npos && first_chunk && pending.size() >= cfg.first_clause_min_chars) {
            for (size_t i = pending.size(); i-- > cfg.first_clause_min_chars; ) {
                const char prev = pending[i - 1];
                const char cur  = pending[i];
                if ((prev == ';' || prev == ':') && std::isspace(static_cast<unsigned char>(cur))) {
                    cut = i;
                    break;
                }
            }
        }

        if (cut == std::string::npos) return {};
        std::string ready = trim(pending.substr(0, cut));
        pending           = (cut < pending.size()) ? pending.substr(cut) : std::string{};
        // Strip leading spaces left in remainder
        size_t lead = 0;
        while (lead < pending.size() && std::isspace(static_cast<unsigned char>(pending[lead]))) ++lead;
        if (lead > 0) pending.erase(0, lead);

        return has_speech_chars(ready) ? ready : std::string{};
    }

    // Split a complete text string into natural sentence groups for one-shot or HTTP streaming synthesis.
    static std::vector<std::string> split_for_synthesis(
        const std::string &         text,
        const StreamChunkerConfig & cfg = {},
        bool                        low_ttfa_first = false) {
        std::vector<std::string> out;
        const std::string cleaned = trim(text);
        if (!has_speech_chars(cleaned)) return out;
        if (!low_ttfa_first && cleaned.size() <= cfg.max_oneshot_chars) {
            out.push_back(cleaned);
            return out;
        }

        // Split into atomic sentences first
        std::vector<std::string> sents;
        size_t start = 0;
        for (size_t i = 0; i < cleaned.size(); ++i) {
            const char c = cleaned[i];
            const bool is_nl = (c == '\n');
            const bool is_end_punct = (c == '.' || c == '!' || c == '?') &&
                                      (i + 1 == cleaned.size() || std::isspace(static_cast<unsigned char>(cleaned[i + 1])));
            if (is_nl || is_end_punct) {
                std::string piece = trim(cleaned.substr(start, i - start + (is_nl ? 0 : 1)));
                if (has_speech_chars(piece)) sents.push_back(std::move(piece));
                start = i + 1;
            }
        }
        if (start < cleaned.size()) {
            std::string tail = trim(cleaned.substr(start));
            if (has_speech_chars(tail)) sents.push_back(std::move(tail));
        }
        if (sents.empty()) return out;

        // Progressive low-TTFA first-clause split: if the opening sentence is long (> first_clause_min_chars),
        // split it cleanly at the earliest natural comma/semicolon/colon or conjunction boundary (>= 18 chars)
        // so first audio starts playing in ~320-400 ms while the rest synthesizes concurrently!
        if (low_ttfa_first && sents[0].size() > cfg.first_clause_min_chars) {
            const std::string & s0 = sents[0];
            size_t cut = std::string::npos;
            const size_t max_scan = std::min(s0.size() - 12, std::max<size_t>(cfg.first_clause_min_chars + 24, 80));
            for (size_t i = 18; i < max_scan; ++i) {
                const char c = s0[i];
                if ((c == ',' || c == ';' || c == ':') && i + 1 < s0.size() &&
                    std::isspace(static_cast<unsigned char>(s0[i + 1]))) {
                    cut = i + 1;
                    break;
                }
            }
            if (cut == std::string::npos) {
                for (const char * conj : {" and ", " but ", " so ", " because ", " while "}) {
                    const size_t p = s0.find(conj, 18);
                    if (p != std::string::npos && p < max_scan) {
                        cut = p;
                        break;
                    }
                }
            }
            if (cut != std::string::npos) {
                std::string head = trim(s0.substr(0, cut));
                std::string tail = trim(s0.substr(cut));
                if (has_speech_chars(head) && has_speech_chars(tail)) {
                    sents[0] = std::move(head);
                    sents.insert(sents.begin() + 1, std::move(tail));
                }
            }
        }

        std::string group;
        for (const auto & s : sents) {
            const bool is_first_group = out.empty();
            const size_t limit = (low_ttfa_first && is_first_group) ? cfg.first_sentence_min_chars : cfg.max_oneshot_chars;
            if (group.empty()) {
                group = s;
                if (low_ttfa_first && is_first_group && (group.size() >= limit || sents.size() > 1)) {
                    out.push_back(std::move(group));
                    group.clear();
                }
            } else if (group.size() + 1 + s.size() > limit) {
                out.push_back(std::move(group));
                group = s;
            } else {
                group += " ";
                group += s;
            }
        }
        if (has_speech_chars(group)) out.push_back(std::move(group));
        return out;
    }
};

// Pure state machine for Wyoming TTS streaming vs. one-shot events (guards against Home Assistant's
// backwards-compatibility `synthesize` event sent inside a `synthesize-start` .. `synthesize-stop` stream).
class WyomingTtsState {
public:
    explicit WyomingTtsState(StreamChunkerConfig cfg = {}) : cfg_(cfg) {}

    void on_start() {
        streaming_     = true;
        audio_started_ = false;
        pending_.clear();
    }

    // Returns zero or one ready clause to synthesize immediately.
    std::string on_chunk(const std::string & chunk) {
        if (!streaming_) return {};
        pending_ += chunk;
        std::string ready = StreamChunker::pop_ready_clause(pending_, !audio_started_, cfg_);
        if (!ready.empty()) audio_started_ = true;
        return ready;
    }

    // Returns true ONLY if this one-shot `synthesize` event should be spoken (false when streaming is active!).
    bool should_handle_oneshot_synthesize() const noexcept {
        return !streaming_;
    }

    // Flush remaining text on `synthesize-stop` and reset streaming flag.
    std::vector<std::string> on_stop() {
        std::vector<std::string> chunks;
        if (!streaming_) return chunks;
        if (!pending_.empty()) {
            chunks = StreamChunker::split_for_synthesis(pending_, cfg_, false);
            pending_.clear();
        }
        streaming_     = false;
        audio_started_ = false;
        return chunks;
    }

    bool is_streaming() const noexcept { return streaming_; }

private:
    StreamChunkerConfig cfg_;
    bool                streaming_     = false;
    bool                audio_started_ = false;
    std::string         pending_;
};

} // namespace llama_voice
