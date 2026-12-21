#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace llama_voice {

struct StreamChunkerConfig {
    // Flush the very first spoken clause early for minimal Time-To-First-Audio (TTFA).
    size_t first_sentence_min_chars  = 28;
    size_t first_clause_min_chars    = 56;
    // Optional sub-clause comma/conjunction fast first flush (0 = disabled; e.g. 20 for low-TTFA LLM streaming).
    size_t first_subclause_min_chars = 0;
    // Buffer subsequent sentences for smooth multi-clause prosody without stretching Reverb-TTS duration.
    size_t next_sentence_min_chars  = 90;
    // Split long non-streaming or trailing text into natural sentence chunks (~155 chars max).
    size_t max_oneshot_chars        = 155;
    // Internal opt-in for runway-aware Chunk 2 pacing: allows clause splitting even when max_oneshot_chars is 60..119.
    bool   allow_sub120_clause_split = false;
};

class StreamChunker {
public:
    // Decode one UTF-8 codepoint starting at s[i] and advance i (invalid bytes advance by 1).
    static uint32_t next_utf8_cp(const std::string & s, size_t & i) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) { ++i; return b0; }
        if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                i += 2;
                return ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F);
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                i += 3;
                return ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                i += 4;
                return ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                       ((uint32_t)(b2 & 0x3F) << 6)  | (uint32_t)(b3 & 0x3F);
            }
        }
        ++i;
        return b0;
    }

    static bool is_utf8_word_cp(uint32_t cp) {
        if (cp < 0x80) return std::isalnum(static_cast<unsigned char>(cp)) || cp == '\'';
        if (cp >= 0x00A0 && cp <= 0x00BF) return false; // NBSP, inverted punct, guillemets
        if (cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x06D4) return false; // Arabic punct
        if (cp >= 0x2000 && cp <= 0x206F) return false; // General punctuation (ellipsis, dashes, quotes)
        if (cp >= 0x3000 && cp <= 0x303F) return false; // CJK symbols & punctuation
        if ((cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
            (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) return false; // Fullwidth punct
        return true;
    }

    static bool has_speech_chars(const std::string & s) {
        for (size_t i = 0; i < s.size(); ) {
            const uint32_t cp = next_utf8_cp(s, i);
            if (cp < 0x80) {
                if (std::isalnum(static_cast<unsigned char>(cp))) return true;
            } else if (is_utf8_word_cp(cp)) {
                return true;
            }
        }
        return false;
    }

    // Count non-directive spoken characters (ignores inline "[mood:...]" / "[chuckle]" tags).
    static size_t spoken_char_count(const std::string & s) {
        size_t n = 0;
        int depth = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '[') {
                ++depth;
                continue;
            }
            if (s[i] == ']' && depth > 0) {
                --depth;
                continue;
            }
            if (depth == 0) ++n;
        }
        return n;
    }

    static std::string trim(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    // Return true when the '.' at `dot_pos` belongs to a decimal, ellipsis, title/abbreviation
    // (Dr., Mr., Prof., St., vs., e.g., i.e., U.S., Jan.), or scientific binomial/initial (T. rex, J. K., c. 1800)
    // and therefore MUST NOT trigger a mid-sentence TTS chunk split.
    static bool is_abbreviation_dot(const std::string & s, size_t dot_pos) {
        if (dot_pos >= s.size() || s[dot_pos] != '.') return false;

        // Decimal number: 3.5
        if (dot_pos > 0 && std::isdigit(static_cast<unsigned char>(s[dot_pos - 1])) &&
            dot_pos + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[dot_pos + 1]))) {
            return true;
        }
        // Ellipsis: ...
        if ((dot_pos > 0 && s[dot_pos - 1] == '.') ||
            (dot_pos + 1 < s.size() && s[dot_pos + 1] == '.')) {
            return true;
        }

        // Scan backward over ASCII letters and internal dots
        size_t w_start = dot_pos;
        while (w_start > 0) {
            const unsigned char ch = static_cast<unsigned char>(s[w_start - 1]);
            if (std::isalpha(ch) || ch == '.') --w_start;
            else break;
        }
        if (w_start == dot_pos) return false;

        std::string low;
        low.reserve(dot_pos - w_start);
        for (size_t k = w_start; k < dot_pos; ++k) {
            low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[k]))));
        }

        size_t next_pos = dot_pos + 1;
        while (next_pos < s.size() && std::isspace(static_cast<unsigned char>(s[next_pos]))) ++next_pos;
        const unsigned char next_ch = (next_pos < s.size()) ? static_cast<unsigned char>(s[next_pos]) : 0;

        // Multi-dot abbreviations (e.g., i.e., U.S., U.K., Ph.D., a.m., p.m., B.C., A.D.)
        if (low.find('.') != std::string::npos) {
            if (low == "e.g" || low == "i.e") return true;
            if (next_ch != 0 && (std::islower(next_ch) || std::isdigit(next_ch))) return true;
            return false;
        }

        // Unambiguous non-sentence-final title / prefix abbreviations
        static const char * const kNeverEnd[] = {
            "mr", "mrs", "ms", "dr", "prof", "rev", "gen", "col", "lt", "sgt", "capt",
            "gov", "sen", "rep", "pres", "hon", "vs", "approx", "ca", "fig", "no", "vol",
            "ch", "pp", "dept", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
            "sept", "oct", "nov", "dec",
        };
        for (const char * a : kNeverEnd) {
            if (low == a) return true;
        }

        // "St." -> Saint (don't split) when at start or preceded by lowercase word ("near St. Louis") or followed by lowercase
        if (low == "st") {
            if (next_ch != 0 && std::islower(next_ch)) return true;
            if (w_start == 0) return true;
            size_t p_end = w_start;
            while (p_end > 0 && std::isspace(static_cast<unsigned char>(s[p_end - 1]))) --p_end;
            size_t p_start = p_end;
            while (p_start > 0 && std::isalnum(static_cast<unsigned char>(s[p_start - 1]))) --p_start;
            if (p_start == p_end || std::islower(static_cast<unsigned char>(s[p_start]))) {
                return true;
            }
            return false;
        }

        // Abbreviations that can end a sentence, so only suppress split if next word is lowercase
        static const char * const kMidOnly[] = {"etc", "jr", "sr", "inc", "corp", "ltd", "ave", "blvd", "rd", "ln"};
        for (const char * a : kMidOnly) {
            if (low == a) return (next_ch != 0 && std::islower(next_ch));
        }

        // Single-letter binomials / initials: "T. rex", "E. coli", "c. 1800", "J. K. Rowling"
        if (low.size() == 1 && next_ch != 0) {
            if (std::islower(next_ch) || std::isdigit(next_ch)) return true;
            if (std::isupper(next_ch) && next_pos + 1 < s.size() && s[next_pos + 1] == '.') return true;
            // Second initial in a chain like "J. K. Rowling"
            if (std::isupper(next_ch) && w_start >= 3 &&
                std::isspace(static_cast<unsigned char>(s[w_start - 1])) &&
                s[w_start - 2] == '.' &&
                std::isalpha(static_cast<unsigned char>(s[w_start - 3]))) {
                return true;
            }
        }
        return false;
    }

    // Return true when index `pos` sits inside an unclosed '[' ... ']' directive tag
    // so StreamChunker never splits mid-directive (e.g. inside "[mood: manic]").
    static bool is_inside_brackets(const std::string & s, size_t pos) {
        int depth = 0;
        const size_t lim = pos < s.size() ? pos : s.size();
        for (size_t i = 0; i < lim; ++i) {
            if (s[i] == '[') ++depth;
            else if (s[i] == ']' && depth > 0) --depth;
        }
        return depth > 0;
    }

    // Map a target spoken-character count (ignoring '[...]' inline directives) to the
    // corresponding byte offset in `s`, never landing inside brackets.
    static size_t byte_offset_for_spoken_chars(const std::string & s, size_t max_spoken) {
        size_t spoken = 0;
        int depth = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '[') {
                ++depth;
                continue;
            }
            if (s[i] == ']' && depth > 0) {
                --depth;
                continue;
            }
            if (depth == 0) {
                if (spoken >= max_spoken) return i;
                ++spoken;
            }
        }
        return s.size();
    }

    // Find a natural clause boundary (comma/semicolon/colon, conjunction, or space fallback)
    // outside '[...]' brackets so an oversized single sentence (> max_spoken_chars) splits
    // cleanly into <= max_spoken_chars chunks without distorting prosody or spiking VRAM.
    static size_t find_oversized_clause_cut(const std::string & s, size_t max_spoken_chars, bool balanced_half = true) {
        const size_t total_spoken = spoken_char_count(s);
        if (total_spoken <= max_spoken_chars || max_spoken_chars < 60) return std::string::npos;

        const size_t hi = byte_offset_for_spoken_chars(s, max_spoken_chars);
        if (hi <= 1) return std::string::npos;
        const size_t min_spoken = std::min<size_t>(40, max_spoken_chars / 3);
        const size_t lo = std::min(hi, byte_offset_for_spoken_chars(s, min_spoken));
        if (lo >= hi) return std::string::npos;

        const size_t target_spoken = balanced_half
            ? std::min(total_spoken / 2, max_spoken_chars - 20)
            : (max_spoken_chars - 15);
        const size_t target = std::clamp(
            byte_offset_for_spoken_chars(s, std::max(min_spoken, target_spoken)), lo, hi);

        size_t best = std::string::npos;
        size_t best_dist = static_cast<size_t>(-1);

        // 1. Prefer comma / semicolon / colon followed by whitespace (outside brackets & numeric lists)
        for (size_t i = lo; i < hi; ++i) {
            const char c = s[i];
            if ((c == ',' || c == ';' || c == ':') && i + 1 < s.size() &&
                std::isspace(static_cast<unsigned char>(s[i + 1])) &&
                !is_inside_brackets(s, i)) {
                if (c == ',' && i > 0 && std::isdigit(static_cast<unsigned char>(s[i - 1])) &&
                    i + 2 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 2]))) {
                    continue;
                }
                const size_t cut_pos = i + 1;
                if (spoken_char_count(s.substr(0, cut_pos)) > max_spoken_chars) continue;
                const size_t dist = (cut_pos > target) ? (cut_pos - target) : (target - cut_pos);
                if (dist < best_dist) {
                    best_dist = dist;
                    best = cut_pos;
                }
            }
        }
        if (best != std::string::npos) return best;

        // 2. Natural conjunction / subordinating boundary
        for (const char * conj : {" and ", " but ", " so ", " because ", " while ", " which ", " although ", " however ", " where ", " when "}) {
            size_t p = s.find(conj, lo);
            while (p != std::string::npos && p <= hi) {
                if (!is_inside_brackets(s, p) && spoken_char_count(s.substr(0, p)) <= max_spoken_chars) {
                    const size_t dist = (p > target) ? (p - target) : (target - p);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best = p;
                    }
                }
                p = s.find(conj, p + 1);
            }
        }
        if (best != std::string::npos) return best;

        // 3. Whitespace fallback outside brackets so even a comma-free run-on sentence stays <= max_spoken_chars
        for (size_t i = hi; i-- > lo; ) {
            if (std::isspace(static_cast<unsigned char>(s[i])) && !is_inside_brackets(s, i)) {
                if (spoken_char_count(s.substr(0, i)) <= max_spoken_chars) {
                    return i;
                }
            }
        }
        return std::string::npos;
    }

    // Attempt to extract one ready clause from `pending` (mutating `pending` to keep the remainder).
    // Returns empty string if more text should be buffered.
    // All character thresholds are measured in SPOKEN characters (ignoring invisible `[expr:...]` / `[mood:...]`
    // directives) so leading tag prefixes never trigger tiny 0.5s openers.
    static std::string pop_ready_clause(
        std::string &               pending,
        bool                        first_chunk,
        const StreamChunkerConfig & cfg = {}) {
        const size_t total_spoken = spoken_char_count(pending);
        const size_t min_sent = first_chunk ? cfg.first_sentence_min_chars : cfg.next_sentence_min_chars;

        auto find_sentence_cut = [&](size_t min_spoken) -> size_t {
            if (total_spoken < min_spoken) return std::string::npos;
            const size_t min_pos = std::max<size_t>(1, byte_offset_for_spoken_chars(pending, min_spoken));
            if (min_pos > pending.size()) return std::string::npos;
            if (first_chunk) {
                // Scan forward for the opening chunk so a multi-sentence burst emits
                // sentence 1 immediately for low TTFA instead of buffering every sentence.
                for (size_t i = min_pos; i < pending.size(); ++i) {
                    const char prev = pending[i - 1];
                    const char cur  = pending[i];
                    if (prev == '\n') return i;
                    if ((prev == '.' || prev == '!' || prev == '?') &&
                        std::isspace(static_cast<unsigned char>(cur)) &&
                        !is_inside_brackets(pending, i - 1)) {
                        if (prev == '.' && is_abbreviation_dot(pending, i - 1)) {
                            continue;
                        }
                        return i;
                    }
                }
            } else {
                // Scan backward up to max_oneshot_chars (spoken) first so multi-sentence streaming bursts
                // never concatenate two long sentences into a single >max_oneshot_chars TTS pass.
                const size_t cap = std::min(pending.size(), byte_offset_for_spoken_chars(pending, cfg.max_oneshot_chars) + 1);
                if (cap > min_pos) {
                    for (size_t i = cap; i-- > min_pos; ) {
                        const char prev = pending[i - 1];
                        const char cur  = pending[i];
                        if (prev == '\n') return i;
                        if ((prev == '.' || prev == '!' || prev == '?') &&
                            std::isspace(static_cast<unsigned char>(cur)) &&
                            !is_inside_brackets(pending, i - 1)) {
                            if (prev == '.' && is_abbreviation_dot(pending, i - 1)) {
                                continue;
                            }
                            return i;
                        }
                    }
                }
                // Fallback if a single sentence exceeded max_oneshot_chars: cut at its earliest terminator.
                for (size_t i = std::max(min_pos, cap); i < pending.size(); ++i) {
                    const char prev = pending[i - 1];
                    const char cur  = pending[i];
                    if (prev == '\n') return i;
                    if ((prev == '.' || prev == '!' || prev == '?') &&
                        std::isspace(static_cast<unsigned char>(cur)) &&
                        !is_inside_brackets(pending, i - 1)) {
                        if (prev == '.' && is_abbreviation_dot(pending, i - 1)) {
                            continue;
                        }
                        return i;
                    }
                }
            }
            // Also allow immediate flush when pending ends right on a sentence terminator (e.g., end of a chunk)
            if (total_spoken >= min_spoken && !is_inside_brackets(pending, pending.size())) {
                const char last = pending.back();
                if (last == '!' || last == '?' || last == '\n') {
                    return pending.size();
                }
                if (last == '.' && pending.size() >= 2 &&
                    !std::isdigit(static_cast<unsigned char>(pending[pending.size() - 2])) &&
                    !is_abbreviation_dot(pending, pending.size() - 1)) {
                    return pending.size();
                }
            }
            return std::string::npos;
        };

        size_t cut = find_sentence_cut(min_sent);

        // Hard streaming cap on oversized single sentences (> max_oneshot_chars):
        // Prevents a single 250+ char follow-on sentence (or a 108-char Chunk 2 behind a short Chunk 1)
        // from stalling TTS until its final period and starving playback.
        const size_t split_floor = cfg.allow_sub120_clause_split ? 60 : 120;
        if (cfg.max_oneshot_chars >= split_floor) {
            const size_t cut_oversize_tol = cfg.allow_sub120_clause_split ? (cfg.max_oneshot_chars + 18) : cfg.max_oneshot_chars;
            const bool no_cut_oversized = (cut == std::string::npos &&
                                           total_spoken > cfg.max_oneshot_chars);
            const bool cut_oversized    = (cut != std::string::npos &&
                                           spoken_char_count(pending.substr(0, cut)) > cut_oversize_tol);
            if (no_cut_oversized || cut_oversized) {
                const bool balanced = cut_oversized || (total_spoken > cfg.max_oneshot_chars + 40);
                const size_t clause_cut = find_oversized_clause_cut(pending, cfg.max_oneshot_chars, balanced);
                if (clause_cut != std::string::npos) {
                    cut = clause_cut;
                }
            }
        }

        // Optional fast first-burst sub-clause flush (for live LLM->TTS SSE streaming):
        // Flush the first natural comma/semicolon/colon or conjunction boundary once >= first_subclause_min_chars (spoken)
        // so TTS starts synthesizing immediately while the LLM is still streaming the opening sentence.
        if (cut == std::string::npos && first_chunk &&
            cfg.first_subclause_min_chars > 0 && total_spoken >= cfg.first_subclause_min_chars) {
            const size_t sub_start = std::max<size_t>(1, byte_offset_for_spoken_chars(pending, cfg.first_subclause_min_chars));
            for (size_t i = sub_start; i < pending.size(); ++i) {
                const char prev = pending[i - 1];
                const char cur  = pending[i];
                if ((prev == ',' || prev == ';' || prev == ':') &&
                    std::isspace(static_cast<unsigned char>(cur)) &&
                    !is_inside_brackets(pending, i - 1)) {
                    // Guard against numeric lists like "1, 2, 3"
                    if (prev == ',' && i >= 2 && std::isdigit(static_cast<unsigned char>(pending[i - 2])) &&
                        i + 1 < pending.size() && std::isdigit(static_cast<unsigned char>(pending[i + 1]))) {
                        continue;
                    }
                    cut = i;
                    break;
                }
            }
            if (cut == std::string::npos && total_spoken >= cfg.first_subclause_min_chars + 16) {
                for (const char * conj : {" and ", " but ", " so ", " because ", " while "}) {
                    size_t p = pending.find(conj, sub_start);
                    while (p != std::string::npos) {
                        if (!is_inside_brackets(pending, p)) {
                            cut = p;
                            break;
                        }
                        p = pending.find(conj, p + 1);
                    }
                    if (cut != std::string::npos) break;
                }
            }
        }

        // For the very first chunk only, also allow flushing on a strong clause break (';' or ':') once long enough (spoken)
        if (cut == std::string::npos && first_chunk && total_spoken >= cfg.first_clause_min_chars) {
            const size_t cl_start = std::max<size_t>(1, byte_offset_for_spoken_chars(pending, cfg.first_clause_min_chars));
            for (size_t i = cl_start; i < pending.size(); ++i) {
                const char prev = pending[i - 1];
                const char cur  = pending[i];
                if ((prev == ';' || prev == ':') &&
                    std::isspace(static_cast<unsigned char>(cur)) &&
                    !is_inside_brackets(pending, i - 1)) {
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
        if (!low_ttfa_first && spoken_char_count(cleaned) <= cfg.max_oneshot_chars) {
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
                                      (i + 1 == cleaned.size() || std::isspace(static_cast<unsigned char>(cleaned[i + 1]))) &&
                                      !is_inside_brackets(cleaned, i) &&
                                      !(c == '.' && is_abbreviation_dot(cleaned, i));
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

        // Break any single oversized sentence (> max_oneshot_chars) at a natural balanced comma/clause
        // boundary outside '[...]' so long stories never produce an orphan 15-char setup + 280-char block.
        const size_t split_floor = cfg.allow_sub120_clause_split ? 60 : 120;
        if (cfg.max_oneshot_chars >= split_floor) {
            std::vector<std::string> balanced;
            balanced.reserve(sents.size() + 2);
            for (auto & raw_s : sents) {
                std::string cur = std::move(raw_s);
                while (spoken_char_count(cur) > cfg.max_oneshot_chars) {
                    const size_t best = find_oversized_clause_cut(cur, cfg.max_oneshot_chars, /*balanced_half=*/true);
                    if (best == std::string::npos) break;
                    std::string head = trim(cur.substr(0, best));
                    std::string tail = trim(cur.substr(best));
                    if (!has_speech_chars(head) || !has_speech_chars(tail)) break;
                    balanced.push_back(std::move(head));
                    cur = std::move(tail);
                }
                if (has_speech_chars(cur)) balanced.push_back(std::move(cur));
            }
            sents = std::move(balanced);
        }

        // Progressive low-TTFA first-clause split: if the opening sentence is long (> first_clause_min_chars spoken),
        // split it cleanly at the earliest natural comma/semicolon/colon or conjunction boundary (>= 18 spoken chars)
        // so first audio starts playing in ~320-400 ms while the rest synthesizes concurrently!
        if (low_ttfa_first && spoken_char_count(sents[0]) > cfg.first_clause_min_chars) {
            const std::string & s0 = sents[0];
            size_t cut = std::string::npos;
            const size_t scan_lo = byte_offset_for_spoken_chars(s0, 18);
            const size_t max_scan = std::min(
                (s0.size() > 12) ? (s0.size() - 12) : s0.size(),
                byte_offset_for_spoken_chars(s0, std::max<size_t>(cfg.first_clause_min_chars + 24, 80)));
            for (size_t i = scan_lo; i < max_scan; ++i) {
                const char c = s0[i];
                if ((c == ',' || c == ';' || c == ':') && i + 1 < s0.size() &&
                    std::isspace(static_cast<unsigned char>(s0[i + 1])) &&
                    !is_inside_brackets(s0, i)) {
                    cut = i + 1;
                    break;
                }
            }
            if (cut == std::string::npos) {
                for (const char * conj : {" and ", " but ", " so ", " because ", " while "}) {
                    size_t p = s0.find(conj, scan_lo);
                    while (p != std::string::npos && p < max_scan) {
                        if (!is_inside_brackets(s0, p)) {
                            cut = p;
                            break;
                        }
                        p = s0.find(conj, p + 1);
                    }
                    if (cut != std::string::npos) break;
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
                // Avoid emitting a jarring tiny orphan sentence (e.g. "The worst part?") by itself
                // when attaching it to the next balanced clause stays reasonably bounded.
                if (!low_ttfa_first && spoken_char_count(group) < 36 &&
                    group.size() + 1 + s.size() <= limit + 45) {
                    group += " ";
                    group += s;
                } else {
                    out.push_back(std::move(group));
                    group = s;
                }
            } else {
                group += " ";
                group += s;
            }
        }
        if (has_speech_chars(group)) out.push_back(std::move(group));
        return out;
    }

    static bool is_cjk_char_cp(uint32_t cp) {
        return (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
               (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF);
    }

    static bool ends_with_continuation_punct(const std::string & s) {
        if (s.empty()) return false;
        const char last_ch = s.back();
        if (last_ch == ',' || last_ch == ';' || last_ch == ':' || last_ch == '-') return true;
        if (s.size() >= 3 && s.compare(s.size() - 3, 3, "...") == 0) return true;
        auto ends_with = [&](const char * suf) {
            const size_t n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        // UTF-8 continuation marks: ellipsis, Arabic comma/semicolon, CJK/fullwidth comma/colon/semicolon
        return ends_with("\xE2\x80\xA6") || // ... (U+2026)
               ends_with("\xD8\x8C")     || // Arabic comma (U+060C)
               ends_with("\xD8\x9B")     || // Arabic semicolon (U+061B)
               ends_with("\xE3\x80\x81") || // CJK ideographic comma (U+3001)
               ends_with("\xEF\xBC\x8C") || // Fullwidth comma (U+FF0C)
               ends_with("\xEF\xBC\x9A") || // Fullwidth colon (U+FF1A)
               ends_with("\xEF\xBC\x9B");   // Fullwidth semicolon (U+FF1B)
    }

    static void extract_utf8_words(const std::string & s, std::vector<std::string> & words, size_t & cjk_chars) {
        words.clear();
        cjk_chars = 0;
        std::string cur;
        for (size_t i = 0; i < s.size(); ) {
            const size_t start = i;
            const uint32_t cp = next_utf8_cp(s, i);
            if (is_utf8_word_cp(cp)) {
                if (is_cjk_char_cp(cp)) ++cjk_chars;
                if (cp < 0x80) {
                    cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
                } else {
                    cur.append(s, start, i - start);
                }
            } else if (!cur.empty()) {
                words.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (!cur.empty()) words.push_back(std::move(cur));
    }

    static bool is_complete_single_command(const std::string & w) {
        static const char * const kCompleteSingles[] = {
            "stop", "cancel", "pause", "resume", "quiet", "silence",
            "yes", "no", "yeah", "nope", "okay", "ok", "thanks", "thank",
            "help", "hello", "hi", "hey", "bye", "goodbye", "repeat", "next", "previous"
        };
        for (const char * cw : kCompleteSingles) {
            if (w == cw) return true;
        }
        return false;
    }

    // Language-agnostic structural gate for confident neural EOT models (e.g. Inworld SAVA).
    // Uses ZERO English grammar word lists so confident neural prosody never gets vetoed by
    // English-only heuristics and scales cleanly to multilingual users (Arabic, CJK, European, etc.).
    // Rejects only universal structural incompleteness:
    //   1) empty / non-speech text
    //   2) explicit continuation punctuation (, ; : - ... / Arabic / CJK equivalents)
    //   3) lone single-word fragments (guards wake-word tails / TV blips like "Jobs." or "Absolutely.")
    //      unless it is an explicit exclamation/question ("Stop!", "Quoi?") or complete single command.
    static bool is_structurally_complete_for_neural_eot(const std::string & raw_text) {
        const std::string s = trim(raw_text);
        if (s.empty() || !has_speech_chars(s)) return false;
        if (ends_with_continuation_punct(s)) return false;

        std::vector<std::string> words;
        size_t cjk_chars = 0;
        extract_utf8_words(s, words, cjk_chars);
        if (words.empty()) return false;
        if (words.size() >= 2 || cjk_chars >= 2) return true;

        const char last_ch = s.back();
        if (last_ch == '!' || last_ch == '?') return true;
        auto ends_with = [&](const char * suf) {
            const size_t n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        if (ends_with("\xD8\x9F") || ends_with("\xEF\xBC\x81") || ends_with("\xEF\xBC\x9F")) return true;
        return is_complete_single_command(words.back());
    }

    // Adaptive Smart-EOS semantic completeness heuristic (zero external model, < 0.01 ms):
    // Returns true when `text` looks like a finished command/utterance so server_vad can fire
    // early (~320 ms silence instead of 700 ms!), and false on mid-thought pauses ("set the...",
    // "turn on the", "and", "um") so the assistant waits patiently without cutting the user off!
    // Used as primary semantic check when no neural EOT is loaded, and strictly as a soft
    // tiebreaker in SAVA's uncertain prosodic band (never hard-vetoing confident neural EOT).
    static bool is_utterance_complete(const std::string & raw_text) {
        const std::string s = trim(raw_text);
        if (s.empty() || !has_speech_chars(s)) return false;

        // Trailing comma, ellipsis, dash, colon, or semicolon strongly signals continuation
        if (ends_with_continuation_punct(s)) return false;
        const char last_ch = s.back();

        // Extract UTF-8 words (lowercased ASCII, preserved non-ASCII scripts)
        std::vector<std::string> words;
        size_t cjk_chars = 0;
        extract_utf8_words(s, words, cjk_chars);
        if (words.empty()) return false;

        const std::string & last_w = words.back();
        // Single-word complete commands (or multi-character unspaced CJK phrases)
        if (words.size() == 1) {
            if (cjk_chars >= 2) return true;
            return is_complete_single_command(last_w);
        }

        // Phrasal particle endings ("on", "off", "up", "down", "in", "out"):
        // - "Turn on" / "Please turn off" / "Can you switch on" -> INCOMPLETE (verb immediately before particle, missing object!)
        // - "Turn the corner light on" / "Switch the kitchen lamp off" / "Turn the volume up" -> COMPLETE (object before particle!)
        auto is_in_list = [](const std::string & w, const char * const * list, size_t n) -> bool {
            for (size_t i = 0; i < n; ++i) {
                if (w == list[i]) return true;
            }
            return false;
        };
        static const char * const kParticles[] = {"on", "off", "up", "down", "in", "out"};
        static const char * const kPhrasalVerbs[] = {
            "turn", "turned", "switch", "switched", "put", "shut", "power", "powered",
            "flip", "flipped", "bring", "brought", "set", "leave", "keep", "crank",
            "bump", "cut", "kill", "toggle", "plug", "plugged", "pull", "push",
            "move", "take", "get", "warm", "cool", "heat", "dim", "brighten"
        };
        if (is_in_list(last_w, kParticles, sizeof(kParticles) / sizeof(kParticles[0]))) {
            const std::string & prev_w = words[words.size() - 2];
            static const char * const kNonObjectBeforeParticle[] = {
                "turn", "switch", "put", "shut", "power", "flip", "bring", "set", "leave", "keep",
                "crank", "bump", "cut", "kill", "toggle", "plug", "pull", "push", "move", "take", "get",
                "is", "are", "was", "were", "be", "been", "to", "for", "of", "the", "a", "an",
                "and", "or", "but", "based", "depend", "depends", "rely", "focus", "wait", "waiting",
                "look", "looking", "go", "going", "come", "coming", "hold", "hang", "stand", "sit", "work"
            };
            if (words.size() >= 3 &&
                !is_in_list(prev_w, kNonObjectBeforeParticle, sizeof(kNonObjectBeforeParticle) / sizeof(kNonObjectBeforeParticle[0]))) {
                // Check if an earlier word in the utterance is a phrasal command verb
                for (size_t wi = 0; wi + 2 < words.size(); ++wi) {
                    if (is_in_list(words[wi], kPhrasalVerbs, sizeof(kPhrasalVerbs) / sizeof(kPhrasalVerbs[0]))) {
                        return true;
                    }
                }
            }
            // Terminal state-assignment endings: "<verb> <object> to on/off"
            // e.g. "Set the thermostat to off.", "Switch the heater to on.", "Change it to off."
            // Still rejects dangling conditionals ("If you set the thermostat to off") and bare "to off".
            if ((last_w == "on" || last_w == "off") && prev_w == "to" && words.size() >= 4) {
                static const char * const kSubordFirst[] = {
                    "if", "when", "while", "because", "although", "though", "since", "unless", "until", "whether"
                };
                static const char * const kStateVerbs[] = {
                    "set", "switch", "switched", "turn", "turned", "change", "changed",
                    "put", "flip", "flipped", "toggle", "toggled", "power", "powered",
                    "move", "moved", "adjust", "adjusted", "keep", "leave"
                };
                const std::string & obj_w = words[words.size() - 3];
                if (!is_in_list(words.front(), kSubordFirst, sizeof(kSubordFirst) / sizeof(kSubordFirst[0])) &&
                    !is_in_list(obj_w, kNonObjectBeforeParticle, sizeof(kNonObjectBeforeParticle) / sizeof(kNonObjectBeforeParticle[0]))) {
                    for (size_t wi = 0; wi + 3 < words.size(); ++wi) {
                        if (is_in_list(words[wi], kStateVerbs, sizeof(kStateVerbs) / sizeof(kStateVerbs[0]))) {
                            return true;
                        }
                    }
                }
            }
            // Elliptical smart-home commands without an explicit leading verb:
            // "Kitchen light on.", "Living room lights off.", "Lamp on.", "Volume up.", "Fan down."
            // Still reject dangling clauses ("What is on", "If the light is on", "I am working on", "Turn on").
            if ((last_w == "on" || last_w == "off" || last_w == "up" || last_w == "down") &&
                words.size() >= 2 && words.size() <= 6 &&
                !is_in_list(prev_w, kNonObjectBeforeParticle, sizeof(kNonObjectBeforeParticle) / sizeof(kNonObjectBeforeParticle[0]))) {
                static const char * const kNonEllipticalFirst[] = {
                    "i", "i'm", "we", "we're", "you", "you're", "they", "they're", "he", "she", "it", "it's",
                    "what", "what's", "who", "where", "when", "why", "how", "which", "whether",
                    "if", "while", "because", "although", "though", "since", "unless", "until",
                    "and", "or", "but", "so", "that", "is", "are", "was", "were", "do", "does", "did",
                    "can", "could", "will", "would", "should", "may", "might", "please", "let", "let's"
                };
                static const char * const kNonEllipticalPrev[] = {
                    "i", "you", "we", "they", "he", "she", "it", "me", "us", "them", "him", "her",
                    "this", "that", "these", "those", "here", "there", "now", "then", "just", "still",
                    "right", "back", "over", "away", "out", "in", "up", "down", "on", "off",
                    "not", "don't", "can't", "won't", "working", "talking", "calling", "counting",
                    "checking", "acting", "based", "built", "focused", "reliant", "plan", "planning"
                };
                if (!is_in_list(words.front(), kNonEllipticalFirst, sizeof(kNonEllipticalFirst) / sizeof(kNonEllipticalFirst[0])) &&
                    !is_in_list(prev_w, kNonEllipticalPrev, sizeof(kNonEllipticalPrev) / sizeof(kNonEllipticalPrev[0]))) {
                    bool has_dangling_verb = false;
                    for (size_t wi = 0; wi + 1 < words.size(); ++wi) {
                        if (is_in_list(words[wi], kNonObjectBeforeParticle, sizeof(kNonObjectBeforeParticle) / sizeof(kNonObjectBeforeParticle[0]))) {
                            // Allow articles/conjunctions inside a device name ("the kitchen light on")
                            const std::string & w = words[wi];
                            if (w != "the" && w != "a" && w != "an" && w != "of" && w != "for") {
                                has_dangling_verb = true;
                                break;
                            }
                        }
                    }
                    if (!has_dangling_verb) return true;
                }
            }
            // "Turn off", "Switch on", "Turn up", "Please turn off", "What is on", "Based on" -> incomplete!
            return false;
        }

        // Trailing dangling words (conjunctions, articles, prepositions, fillers, transitive command verbs)
        static const char * kDangling[] = {
            "and", "or", "but", "so", "if", "when", "while", "because", "although", "though",
            "that", "which", "who", "where", "whether",
            "the", "a", "an", "this", "these", "those", "my", "your", "our", "their", "his", "her",
            "to", "for", "of", "in", "on", "at", "with", "from", "about", "into", "onto", "by", "as",
            "um", "uh", "er", "erm", "like", "well",
            "set", "turn", "switch", "play", "open", "close", "dim", "brighten", "adjust",
            "change", "tell", "show", "give", "make", "put", "add", "remove", "remind", "schedule",
            "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did",
            "can", "could", "will", "would", "should", "may", "might"
        };
        if (last_w == "please") {
            // "Can you please" / "Could you please" / "Just please" -> waiting for the command.
            // "Let's have quiet, please." / "Turn off the lights, please." / "Set the lamp to on, please." -> complete!
            if (words.size() < 3) return false;
            const std::string & prev_w = words[words.size() - 2];
            if (prev_w == "on" || prev_w == "off" || prev_w == "up" || prev_w == "down") {
                std::string without_please;
                for (size_t wi = 0; wi + 1 < words.size(); ++wi) {
                    if (wi > 0) without_please.push_back(' ');
                    without_please += words[wi];
                }
                return is_utterance_complete(without_please);
            }
            static const char * const kPrePleaseDangling[] = {
                "you", "just", "now", "also", "then", "uh", "um", "hey", "jarvis", "hal"
            };
            if (is_in_list(prev_w, kPrePleaseDangling, sizeof(kPrePleaseDangling) / sizeof(kPrePleaseDangling[0])) ||
                is_in_list(prev_w, kDangling, sizeof(kDangling) / sizeof(kDangling[0]))) {
                return false;
            }
            return true;
        }
        for (const char * w : kDangling) {
            if (last_w == w) return false;
        }

        // Explicit terminal punctuation (. ? !) with non-dangling last word -> definitely complete!
        if (last_ch == '.' || last_ch == '?' || last_ch == '!') return true;
        // Multi-word utterance ending cleanly on a content noun/adjective/number/adverb -> complete!
        return words.size() >= 2;
    }
};

// Pure state machine for Wyoming TTS streaming vs. one-shot events (guards against Home Assistant's
// backwards-compatibility `synthesize` event sent inside a `synthesize-start` .. `synthesize-stop` stream).
class WyomingTtsState {
public:
    explicit WyomingTtsState(StreamChunkerConfig cfg = {}) : cfg_(cfg) {}

    static constexpr double kGpuContentionRtf = 0.65;

    void on_start() {
        streaming_           = true;
        audio_started_       = false;
        emitted_chunks_      = 0;
        last_emitted_spoken_ = 0;
        play_runway_s_       = -1.0;
        last_synth_rtf_      = 0.0;
        gpu_contended_       = false;
        pending_.clear();
    }

    // Signal live shared-GPU contention (e.g. co-resident local LLM actively generating on /slots
    // or recent TTS synthesis RTF >= 0.65). Under shared-GPU contention, per-call GPU queue latency
    // (~2 s fixed floor) dominates small chunks, so Chunk 1 builds >= 4 s runway and follow-on chunks
    // batch to 100..155 spoken chars instead of shrinking into tiny 25..51-char fragments.
    void set_gpu_contended(bool contended) noexcept {
        gpu_contended_ = contended;
    }

    bool is_gpu_contended() const noexcept {
        return gpu_contended_ || (last_synth_rtf_ >= kGpuContentionRtf);
    }

    // Feed actual synthesized duration & wall-clock synth time so follow-on chunk sizing adapts
    // to slow dramatic voices or live LLM GPU contention (preventing Chunk 1 -> Chunk 2 starvation).
    void record_emitted_audio(double audio_s, double synth_s) {
        if (audio_s <= 0.0) return;
        const double rtf = (synth_s > 0.0) ? (synth_s / audio_s) : 0.0;
        if (rtf > 0.0) {
            last_synth_rtf_ = (last_synth_rtf_ > 0.0) ? (0.4 * last_synth_rtf_ + 0.6 * rtf) : rtf;
            if (rtf < 0.50 && last_synth_rtf_ < 0.55) {
                gpu_contended_ = false;
            }
        }
        if (play_runway_s_ < 0.0) {
            // Chunk 1 playback begins right as Chunk 1 finishes synthesizing.
            play_runway_s_ = audio_s;
        } else {
            // Subsequent chunks synthesize while previous audio is draining.
            play_runway_s_ = std::max(0.0, play_runway_s_ - std::max(0.0, synth_s)) + audio_s;
        }
    }

    void reset_runway() noexcept {
        play_runway_s_  = -1.0;
        last_synth_rtf_ = 0.0;
        gpu_contended_  = false;
    }

    double play_runway_s() const noexcept { return play_runway_s_; }
    double last_synth_rtf() const noexcept { return last_synth_rtf_; }

    // Compute Chunk 1 config: snappy default (28 spoken chars) when GPU is idle; under active
    // shared-GPU contention, hold streaming Chunk 1 to >= 72 spoken chars (~4.0-5.0 s runway)
    // so Chunk 2 has room to finish without stalling (short replies still flush immediately on on_stop).
    StreamChunkerConfig effective_first_cfg() const {
        static const bool pacing_enabled = []() {
            const char * e = std::getenv("GGML_ARIFI_WYOMING_C2_PACING");
            return !(e && e[0] == '0');
        }();
        if (!pacing_enabled || !gpu_contended_) return cfg_;
        StreamChunkerConfig wide = cfg_;
        wide.first_sentence_min_chars = std::min(
            cfg_.max_oneshot_chars,
            std::max<size_t>(cfg_.first_sentence_min_chars, 72));
        return wide;
    }

    // Compute runway- & contention-aware chunking config for Chunk 2+ (kill-switch: GGML_ARIFI_WYOMING_C2_PACING=0):
    //  - Shared-GPU contention (gpu_contended_ or observed RTF >= 0.65): NEVER shrink into tiny 25-51 char
    //    fragments (which multiply the fixed ~2 s GPU queue tax and drive RTF > 1.0). Instead batch clean
    //    100..155-spoken-char clauses so RTF drops back to ~0.45-0.56 and playback never starves.
    //  - Uncontended slow voices (RTF < 0.65 with short < 4.8 s Chunk 1 runway): keep linear runway pacing
    //    (60..155 spoken chars) so Chunk 2 finishes comfortably inside Chunk 1 playback.
    StreamChunkerConfig effective_follow_cfg() const {
        static const bool pacing_enabled = []() {
            const char * e = std::getenv("GGML_ARIFI_WYOMING_C2_PACING");
            return !(e && e[0] == '0');
        }();
        if (!pacing_enabled || !audio_started_) return cfg_;

        if (is_gpu_contended()) {
            StreamChunkerConfig batched = cfg_;
            batched.next_sentence_min_chars = std::min(
                cfg_.max_oneshot_chars,
                std::max<size_t>(cfg_.next_sentence_min_chars, 100));
            batched.max_oneshot_chars         = cfg_.max_oneshot_chars;
            batched.allow_sub120_clause_split = false;
            return batched;
        }

        double runway_s = play_runway_s_;
        if (runway_s < 0.0) {
            if (emitted_chunks_ == 1 && last_emitted_spoken_ > 0) {
                runway_s = static_cast<double>(last_emitted_spoken_) / 15.0;
            } else {
                return cfg_;
            }
        }
        if (runway_s >= 4.8) return cfg_;

        double sec_per_char = 0.042;
        if (last_synth_rtf_ > 0.45) {
            sec_per_char = std::clamp(last_synth_rtf_ / 11.0, 0.042, 0.065);
        }
        const double synth_budget_s = std::max(0.8, runway_s - 0.55);
        const size_t safe_max = std::clamp<size_t>(
            static_cast<size_t>(synth_budget_s / sec_per_char),
            60, cfg_.max_oneshot_chars);
        if (safe_max >= cfg_.max_oneshot_chars) return cfg_;

        StreamChunkerConfig tight = cfg_;
        tight.max_oneshot_chars         = safe_max;
        tight.next_sentence_min_chars   = std::min(cfg_.next_sentence_min_chars, std::max<size_t>(48, safe_max - 14));
        tight.allow_sub120_clause_split = true;
        return tight;
    }

    // Returns zero or one ready clause to synthesize immediately.
    std::string on_chunk(const std::string & chunk) {
        if (!streaming_) return {};
        const bool was_empty_first = !audio_started_ && !has_nonspace_outside_brackets(pending_) && !chunk.empty();
        pending_ += chunk;
        const StreamChunkerConfig first_cfg = effective_first_cfg();
        if (was_empty_first) {
            // If a single incoming chunk already holds a complete short multi-sentence reply
            // (first_sentence_min_chars..max_oneshot_chars, e.g. a 55-char status or 104-char
            // 2-sentence joke from HA), keep it in ONE cohesive TTS pass instead of splitting at
            // the first '?'/'.' into two separate takes with an audible seam or mid-joke stall!
            const std::string trimmed = StreamChunker::trim(pending_);
            const size_t sp_n = StreamChunker::spoken_char_count(trimmed);
            if (sp_n >= first_cfg.first_sentence_min_chars && sp_n <= first_cfg.max_oneshot_chars &&
                ends_with_sentence_terminal(trimmed)) {
                pending_.clear();
                audio_started_       = true;
                emitted_chunks_     += 1;
                last_emitted_spoken_ = sp_n;
                return trimmed;
            }
        }
        const StreamChunkerConfig use_cfg = audio_started_ ? effective_follow_cfg() : first_cfg;
        std::string ready = StreamChunker::pop_ready_clause(pending_, !audio_started_, use_cfg);
        if (!ready.empty()) {
            audio_started_       = true;
            emitted_chunks_     += 1;
            last_emitted_spoken_ = StreamChunker::spoken_char_count(ready);
        }
        return ready;
    }

private:
    static bool has_nonspace_outside_brackets(const std::string & s) {
        int depth = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '[') { ++depth; continue; }
            if (s[i] == ']' && depth > 0) { --depth; continue; }
            if (depth == 0 && !std::isspace(static_cast<unsigned char>(s[i]))) return true;
        }
        return false;
    }
    static bool ends_with_sentence_terminal(const std::string & s) {
        if (s.empty()) return false;
        size_t i = s.size();
        while (i > 0) {
            const unsigned char c = static_cast<unsigned char>(s[i - 1]);
            if (std::isspace(c) || c == '"' || c == '\'' || c == ')') {
                --i;
                continue;
            }
            // UTF-8 closing double quotes (E2 80 9D / E2 80 99)
            if (i >= 3 && static_cast<unsigned char>(s[i - 3]) == 0xE2 &&
                static_cast<unsigned char>(s[i - 2]) == 0x80 &&
                (static_cast<unsigned char>(s[i - 1]) == 0x9D || static_cast<unsigned char>(s[i - 1]) == 0x99)) {
                i -= 3;
                continue;
            }
            break;
        }
        if (i == 0) return false;
        const char last = s[i - 1];
        if (last == '?' || last == '!') return true;
        if (last == '.' && !StreamChunker::is_abbreviation_dot(s, i - 1)) return true;
        // CJK full-width sentence terminators (。！？)
        if (i >= 3) {
            const unsigned char b0 = static_cast<unsigned char>(s[i - 3]);
            const unsigned char b1 = static_cast<unsigned char>(s[i - 2]);
            const unsigned char b2 = static_cast<unsigned char>(s[i - 1]);
            if ((b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) ||
                (b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F))) {
                return true;
            }
        }
        return false;
    }

public:

    // Returns true ONLY if this one-shot `synthesize` event should be spoken (false when streaming is active!).
    bool should_handle_oneshot_synthesize() const noexcept {
        return !streaming_;
    }

    // Flush remaining text on `synthesize-stop` and reset streaming flag.
    std::vector<std::string> on_stop() {
        std::vector<std::string> chunks;
        if (!streaming_) return chunks;
        if (!pending_.empty()) {
            const StreamChunkerConfig eff = audio_started_ ? effective_follow_cfg() : cfg_;
            if (eff.max_oneshot_chars < cfg_.max_oneshot_chars &&
                StreamChunker::spoken_char_count(pending_) > eff.max_oneshot_chars + 18) {
                // Keep the immediate Chunk 2 safely inside Chunk 1's playback runway (avoiding
                // tiny <24-char orphan tails), then let Chunk 3+ use the full max_oneshot_chars budget.
                std::string trial = pending_;
                std::string head = StreamChunker::pop_ready_clause(trial, /*first_chunk=*/false, eff);
                if (!head.empty() && StreamChunker::spoken_char_count(trial) >= 24) {
                    chunks.push_back(std::move(head));
                    pending_ = std::move(trial);
                }
            }
            if (!pending_.empty()) {
                auto tail = StreamChunker::split_for_synthesis(pending_, cfg_, false);
                chunks.insert(chunks.end(), std::make_move_iterator(tail.begin()), std::make_move_iterator(tail.end()));
            }
            pending_.clear();
        }
        // Keep play_runway_s_ and last_synth_rtf_ readable while the caller synthesizes `chunks`
        // returned by on_stop(); on_start() / reset_runway() clear them for the next reply.
        streaming_           = false;
        audio_started_       = false;
        emitted_chunks_      = 0;
        last_emitted_spoken_ = 0;
        return chunks;
    }

    bool is_streaming() const noexcept { return streaming_; }

private:
    StreamChunkerConfig cfg_;
    bool                streaming_           = false;
    bool                audio_started_       = false;
    size_t              emitted_chunks_      = 0;
    size_t              last_emitted_spoken_ = 0;
    double              play_runway_s_       = -1.0;
    double              last_synth_rtf_      = 0.0;
    bool                gpu_contended_       = false;
    std::string         pending_;
};

} // namespace llama_voice
