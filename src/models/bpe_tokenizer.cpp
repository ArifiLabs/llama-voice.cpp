#include "llama_voice/bpe_tokenizer.hpp"
#include "llama_voice/stream_chunker.hpp"

#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace llama_voice {

namespace {

std::string encode_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 codepoint starting at s[pos], returning codepoint and byte length.
std::pair<uint32_t, size_t> next_utf8(const std::string & s, size_t pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) return {b0, 1};
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        return {cp, 2};
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        return {cp, 3};
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        return {cp, 4};
    }
    return {b0, 1};
}

bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' || cp == 0x00A0;
}

bool is_cp_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool is_cp_mark(uint32_t cp) {
    // Combining diacritical marks, Arabic harakat/tashkeel, Hebrew niqqud, Indic vowel signs
    if (cp >= 0x0300 && cp <= 0x036F) return true;
    if (cp >= 0x0591 && cp <= 0x05BD) return true;
    if (cp == 0x05BF || cp == 0x05C1 || cp == 0x05C2 || cp == 0x05C4 || cp == 0x05C5 || cp == 0x05C7) return true;
    if (cp >= 0x0610 && cp <= 0x061A) return true;
    if (cp >= 0x064B && cp <= 0x065F) return true;
    if (cp == 0x0670) return true;
    if (cp >= 0x06D6 && cp <= 0x06ED) return true;
    return false;
}

bool is_cp_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    // Latin-1 / Latin Extended (en, de, es, fr, it, pl, pt, ro, vi, tr, etc.)
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true;
    // Greek & Coptic
    if (cp >= 0x0370 && cp <= 0x03FF) return true;
    // Cyrillic
    if (cp >= 0x0400 && cp <= 0x052F) return true;
    // Armenian & Hebrew
    if (cp >= 0x0530 && cp <= 0x05FF && !is_cp_mark(cp)) return true;
    // Arabic, Syriac, Arabic Supplement / Extended (exclude Arabic digits & punctuation ، ؛ ؟)
    if (cp >= 0x0600 && cp <= 0x077F && !is_cp_mark(cp) &&
        !(cp >= 0x0660 && cp <= 0x0669) && !(cp >= 0x06F0 && cp <= 0x06F9) &&
        cp != 0x060C && cp != 0x061B && cp != 0x061F) return true;
    if (cp >= 0x08A0 && cp <= 0x08FF && !is_cp_mark(cp)) return true;
    // Indic, Thai, Lao, Tibetan, Myanmar, Georgian, Ethiopic
    if (cp >= 0x0900 && cp <= 0x137F) return true;
    // Kana, CJK, Hangul
    if (cp >= 0x3040 && cp <= 0x30FF) return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

bool is_cp_digit_any(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true; // Arabic-Indic digits
    if (cp >= 0x06F0 && cp <= 0x06F9) return true; // Extended Arabic-Indic digits
    return false;
}

bool match_contraction(const std::string & s, size_t pos, size_t & out_len) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return false;
    auto lower = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
    const char c1 = lower(s[pos + 1]);
    if (pos + 2 < s.size()) {
        const char c2 = lower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            out_len = 3;
            return true;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        out_len = 2;
        return true;
    }
    return false;
}

// Matches OmniVoice's RuleDurationEstimator character weights across 600+ languages.
double char_weight(uint32_t cp, double arabic_weight = 1.65) {
    if (is_cp_mark(cp)) return 0.0;
    if (is_cp_space(cp)) return 0.2;
    if (is_cp_digit_any(cp)) return 3.5;
    // Arabic / Hebrew (abjad: unwritten short vowels need extra duration on native Arabic sentences;
    // inline vowelized proper nouns embedded inside Latin prose use compact weight so excess frames
    // never bleed into adjacent English words).
    if ((cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0x0600 && cp <= 0x077F) || (cp >= 0x08A0 && cp <= 0x08FF)) {
        if (cp == 0x060C || cp == 0x061B || cp == 0x061F) return 0.5; // Arabic comma/semicolon/question
        return arabic_weight;
    }
    // Indic / Khmer / Myanmar / Tibetan (abugida)
    if ((cp >= 0x0900 && cp <= 0x0DFF) || (cp >= 0x0F00 && cp <= 0x109F)) return 1.8;
    // Thai / Lao
    if (cp >= 0x0E00 && cp <= 0x0EFF) return 1.5;
    // Ethiopic
    if (cp >= 0x1200 && cp <= 0x137F) return 3.0;
    // Kana
    if (cp >= 0x3040 && cp <= 0x30FF) return 2.2;
    // Hangul
    if (cp >= 0xAC00 && cp <= 0xD7AF) return 2.5;
    // CJK Ideographs
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || cp > 0x20000) return 3.0;
    if (is_cp_letter(cp)) return 1.0;
    // Punctuation / symbols
    return 0.5;
}

bool is_sentence_pause_cp(uint32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' ||
           cp == 0x061F || // Arabic question mark
           cp == 0x3002 || // CJK full stop
           cp == 0xFF01 || // Fullwidth exclamation
           cp == 0xFF1F || // Fullwidth question
           cp == 0x2026;   // Horizontal ellipsis
}

bool is_clause_pause_cp(uint32_t cp) {
    return cp == ',' || cp == ';' || cp == ':' ||
           cp == 0x060C || // Arabic comma
           cp == 0x061B || // Arabic semicolon
           cp == 0x3001 || // CJK enumeration comma
           cp == 0xFF0C || // Fullwidth comma
           cp == 0xFF1B || // Fullwidth semicolon
           cp == 0xFF1A;   // Fullwidth colon
}

double string_weight(const std::string & s, bool punct_pause = true) {
    size_t last_spoken = 0;
    bool has_spoken = false;
    int latin_letters = 0;
    int arabic_letters = 0;
    {
        bool in_br = false;
        size_t p = 0;
        while (p < s.size()) {
            auto [cp, len] = next_utf8(s, p);
            if (cp == '[') in_br = true;
            else if (cp == ']') in_br = false;
            else if (!in_br && (is_cp_letter(cp) || is_cp_digit_any(cp))) {
                last_spoken = p;
                has_spoken = true;
                if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0x00C0 && cp <= 0x02AF)) {
                    ++latin_letters;
                } else if ((cp >= 0x0600 && cp <= 0x077F) || (cp >= 0x08A0 && cp <= 0x08FF)) {
                    ++arabic_letters;
                }
            }
            p += len;
        }
    }
    const double arabic_w = (latin_letters > arabic_letters && arabic_letters > 0) ? 1.20 : 1.65;

    double w = 0.0;
    size_t i = 0;
    bool in_br = false;
    bool prev_digit = false;
    bool in_punct_run = false;
    while (i < s.size()) {
        auto [cp, len] = next_utf8(s, i);
        if (cp == '[') {
            in_br = true;
            in_punct_run = false;
            w += char_weight(cp, arabic_w);
            prev_digit = false;
            i += len;
            continue;
        }
        if (cp == ']') {
            in_br = false;
            in_punct_run = false;
            w += char_weight(cp, arabic_w);
            prev_digit = false;
            i += len;
            continue;
        }

        const bool is_internal = punct_pause && !in_br && has_spoken && i < last_spoken;
        if (is_internal && (is_sentence_pause_cp(cp) || is_clause_pause_cp(cp))) {
            uint32_t next_cp = 0;
            if (i + len < s.size()) {
                next_cp = next_utf8(s, i + len).first;
            }
            const bool inside_num = prev_digit && is_cp_digit_any(next_cp);
            const bool is_abbr = (cp == '.' && StreamChunker::is_abbreviation_dot(s, i));
            if (!inside_num && !is_abbr) {
                if (!in_punct_run) {
                    w += is_sentence_pause_cp(cp) ? 3.0 : 1.5;
                    in_punct_run = true;
                } else {
                    w += 0.25;
                }
                prev_digit = false;
                i += len;
                continue;
            }
        }

        if (!is_cp_space(cp)) {
            in_punct_run = false;
        }
        w += char_weight(cp, arabic_w);
        prev_digit = is_cp_digit_any(cp);
        i += len;
    }
    return w;
}

} // namespace

bool BpeTokenizer::load_from_gguf(gguf_context * gctx, std::string * err) {
    // Initialize GPT-2 bytes_to_unicode table
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_utf8_[b] = encode_utf8(cp);
    }

    const int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    const int64_t mrg_key = gguf_find_key(gctx, "tokenizer.ggml.merges");
    if (tok_key < 0 || mrg_key < 0) {
        if (err) *err = "GGUF missing tokenizer.ggml.tokens or tokenizer.ggml.merges";
        return false;
    }

    const size_t n_tokens = gguf_get_arr_n(gctx, tok_key);
    id_to_token_.resize(n_tokens);
    is_special_id_.assign(n_tokens, 0);
    token_to_id_.clear();
    token_to_id_.reserve(n_tokens * 2);
    special_tokens_.clear();
    utf8_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        if (!byte_to_utf8_[b].empty()) utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }

    const int64_t tt_key = gguf_find_key(gctx, "tokenizer.ggml.token_type");
    const int32_t * ttypes = (tt_key >= 0) ? static_cast<const int32_t *>(gguf_get_arr_data(gctx, tt_key)) : nullptr;

    for (size_t i = 0; i < n_tokens; ++i) {
        const char * str = gguf_get_arr_str(gctx, tok_key, i);
        std::string tok  = str ? str : "";
        id_to_token_[i]  = tok;
        if (!tok.empty()) {
            token_to_id_[tok] = static_cast<int32_t>(i);
            if (ttypes && ttypes[i] == 3) {
                special_tokens_.push_back({tok, static_cast<int32_t>(i)});
                is_special_id_[i] = 1;
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    const size_t n_merges = gguf_get_arr_n(gctx, mrg_key);
    merge_ranks_.clear();
    merge_ranks_.reserve(n_merges * 2);
    for (size_t i = 0; i < n_merges; ++i) {
        const char * m = gguf_get_arr_str(gctx, mrg_key, i);
        if (m) {
            merge_ranks_[m] = static_cast<int32_t>(i);
        }
    }

    const int64_t eos_k = gguf_find_key(gctx, "tokenizer.ggml.eos_token_id");
    if (eos_k >= 0) eos_id_ = static_cast<int32_t>(gguf_get_val_u32(gctx, eos_k));
    int64_t pad_k = gguf_find_key(gctx, "tokenizer.ggml.pad_token_id");
    if (pad_k < 0) pad_k = gguf_find_key(gctx, "tokenizer.ggml.padding_token_id");
    if (pad_k >= 0) pad_id_ = static_cast<int32_t>(gguf_get_val_u32(gctx, pad_k));

    return true;
}

std::vector<std::string> BpeTokenizer::pretokenize_qwen2(const std::string & s) {
    // Matches Qwen2 regex:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();

    while (i < n) {
        // 1. Contraction (?i:'s|'t|'re|'ve|'m|'ll|'d)
        size_t clen = 0;
        if (match_contraction(s, i, clen)) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        auto [cp0, len0] = next_utf8(s, i);

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_cp_letter(cp0)) {
            size_t j = i + len0;
            while (j < n) {
                auto [cp, l] = next_utf8(s, j);
                if (!is_cp_letter(cp)) break;
                j += l;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_cp_digit(cp0) && i + len0 < n) {
            auto [cp1, len1] = next_utf8(s, i + len0);
            if (is_cp_letter(cp1)) {
                size_t j = i + len0 + len1;
                while (j < n) {
                    auto [cp, l] = next_utf8(s, j);
                    if (!is_cp_letter(cp)) break;
                    j += l;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if (is_cp_digit(cp0)) {
            out.push_back(s.substr(i, len0));
            i += len0;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        auto starts_punct = [&](size_t pos) -> bool {
            if (pos >= n) return false;
            auto [cp, l] = next_utf8(s, pos);
            (void) l;
            return !is_cp_space(cp) && !is_cp_letter(cp) && !is_cp_digit(cp);
        };
        if (starts_punct(i) || (cp0 == ' ' && starts_punct(i + len0))) {
            size_t j = (cp0 == ' ') ? (i + len0) : i;
            while (j < n) {
                auto [cp, l] = next_utf8(s, j);
                if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                j += l;
            }
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_space(cp0)) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n) {
                auto [cp, l] = next_utf8(s, j);
                if (!is_cp_space(cp)) break;
                if (cp == '\r' || cp == '\n') last_nl = j + l;
                j += l;
            }
            if (last_nl != std::string::npos) {
                out.push_back(s.substr(i, last_nl - i));
                i = last_nl;
                continue;
            }
            // If whitespace run of length > 1 is followed by non-space, leave last space for next token
            if (j < n) {
                // Find start of last space codepoint
                size_t prev = i;
                size_t cur  = i;
                while (cur < j) {
                    prev = cur;
                    cur += next_utf8(s, cur).second;
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        out.push_back(s.substr(i, len0));
        i += len0;
    }

    return out;
}

void BpeTokenizer::bpe_encode_chunk(const std::string & chunk, std::vector<int32_t> & out) const {
    if (chunk.empty()) return;

    std::vector<std::string> word;
    word.reserve(chunk.size());
    for (unsigned char c : chunk) {
        word.push_back(byte_to_utf8_[c]);
    }

    if (word.size() > 1) {
        std::string key;
        while (word.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t  best_idx  = std::string::npos;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                key.clear();
                key.append(word[i]);
                key.push_back(' ');
                key.append(word[i + 1]);
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_idx == std::string::npos) break;

            const std::string first  = word[best_idx];
            const std::string second = word[best_idx + 1];
            const std::string merged = first + second;

            std::vector<std::string> next;
            next.reserve(word.size());
            size_t i = 0;
            while (i < word.size()) {
                if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(std::move(word[i]));
                    ++i;
                }
            }
            word = std::move(next);
        }
    }

    for (const auto & piece : word) {
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string & text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    size_t seg_start = 0;

    auto flush_segment = [&](size_t end_pos) {
        if (end_pos <= seg_start) return;
        const std::string seg = text.substr(seg_start, end_pos - seg_start);
        for (const auto & chunk : pretokenize_qwen2(seg)) {
            bpe_encode_chunk(chunk, ids);
        }
    };

    while (pos < text.size()) {
        bool matched = false;
        for (const auto & [st, sid] : special_tokens_) {
            if (pos + st.size() <= text.size() &&
                text.compare(pos, st.size(), st) == 0) {
                flush_segment(pos);
                ids.push_back(sid);
                pos += st.size();
                seg_start = pos;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ++pos;
        }
    }
    flush_segment(text.size());
    return ids;
}

std::string BpeTokenizer::decode_debug(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_token_.size()) {
            out += id_to_token_[static_cast<size_t>(id)];
        }
    }
    return out;
}

std::string BpeTokenizer::decode_token_utf8(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    const size_t idx = static_cast<size_t>(id);
    if (skip_special && idx < is_special_id_.size() && is_special_id_[idx]) return {};
    const std::string & tok = id_to_token_[idx];
    if (idx < is_special_id_.size() && is_special_id_[idx]) return tok;
    std::string out;
    out.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        auto [cp, len] = next_utf8(tok, pos);
        (void) cp;
        const std::string ch = tok.substr(pos, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(ch);
        }
        pos += len;
    }
    return out;
}

std::string BpeTokenizer::decode_utf8(const std::vector<int32_t> & ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token_utf8(id, skip_special);
    return out;
}

std::string BpeTokenizer::clean_text(const std::string & text, bool keep_brackets) {
    std::string tmp;
    tmp.reserve(text.size());
    bool prev_space = true;
    for (char c : text) {
        if (c == '(' || c == ')' || c == '{' || c == '}') {
            continue;
        }
        if (!keep_brackets && (c == '[' || c == ']')) {
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!prev_space) {
                tmp.push_back(' ');
                prev_space = true;
            }
        } else {
            tmp.push_back(c);
            prev_space = false;
        }
    }
    if (!tmp.empty() && tmp.back() == ' ') {
        tmp.pop_back();
    }
    return tmp;
}

std::string BpeTokenizer::format_reverb_prompt(
    const std::string & text,
    const std::string & reference_text,
    const std::string & language) {
    return "<|denoise|><|lang_start|>" + language + "<|lang_end|><|instruct_start|>None<|instruct_end|><|text_start|>" +
           reference_text + " " + text + "<|text_end|>";
}

std::string BpeTokenizer::format_omnivoice_prompt(
    const std::string & text,
    const std::string & reference_text,
    const std::string & language,
    const std::string & instruct,
    bool                denoise) {
    std::string out;
    if (denoise && !reference_text.empty()) {
        out += "<|denoise|>";
    }
    const std::string lang_str = language.empty() ? std::string("None") : language;
    const std::string inst_str = instruct.empty() ? std::string("None") : instruct;
    out += "<|lang_start|>" + lang_str + "<|lang_end|>";
    out += "<|instruct_start|>" + inst_str + "<|instruct_end|>";
    out += "<|text_start|>";
    if (!reference_text.empty()) {
        out += reference_text;
        if (!text.empty()) out.push_back(' ');
    }
    out += text;
    out += "<|text_end|>";
    return out;
}

int BpeTokenizer::estimate_frames(
    const std::string & text,
    const std::string & reference_text,
    int reference_frames,
    float speed) {
    const char * env_pp = std::getenv("GGML_ARIFI_PUNCT_PAUSE");
    const bool punct_pause = !(env_pp && env_pp[0] == '0');
    const double ref_w = std::max(string_weight(reference_text, punct_pause), 1e-6);
    const double txt_w = string_weight(text, punct_pause);
    double w_per_frame = ref_w / static_cast<double>(std::max(reference_frames, 1));
    // Guard against hurried short reference clips (e.g. >16 chars/s forcing rushed speech) or
    // overly sparse dramatic pauses (<12 chars/s stretching short replies) on real >=30-frame voices.
    const char * env_pc = std::getenv("GGML_ARIFI_PACE_CLAMP");
    if (reference_frames >= 30 && !(env_pc && env_pc[0] == '0')) {
        w_per_frame = std::clamp(w_per_frame, 0.44, 0.55);
    }
    double frames = txt_w / w_per_frame;
    if (frames < 50.0) {
        frames = 50.0 * std::cbrt(frames / 50.0);
    }
    const int raw_frames = std::max(1, static_cast<int>(frames));
    return std::max(1, static_cast<int>(std::lround(static_cast<double>(raw_frames) / std::max(speed, 0.25f))));
}

std::vector<std::string> BpeTokenizer::split_text(
    const std::string & text,
    const std::string & reference_text,
    int reference_frames,
    int longest_frames,
    int piece_frames) {
    if (estimate_frames(text, reference_text, reference_frames, 1.0f) <= longest_frames) {
        return {text};
    }

    // Split at sentence endings (?<= [.!?]) \s+, guarding against dotted abbreviations (Dr., St., T. rex, U.S., 3.5)
    std::vector<std::string> sentences;
    size_t start = 0;
    for (size_t i = 0; i + 1 < text.size(); ++i) {
        if ((text[i] == '.' || text[i] == '!' || text[i] == '?') &&
            std::isspace(static_cast<unsigned char>(text[i + 1])) &&
            !(text[i] == '.' && StreamChunker::is_abbreviation_dot(text, i))) {
            sentences.push_back(clean_text(text.substr(start, i + 1 - start)));
            size_t j = i + 1;
            while (j < text.size() && std::isspace(static_cast<unsigned char>(text[j]))) ++j;
            start = j;
            i = j - 1;
        }
    }
    if (start < text.size()) {
        std::string tail = clean_text(text.substr(start));
        if (!tail.empty()) sentences.push_back(std::move(tail));
    }

    std::vector<std::string> pieces;
    for (const auto & s : sentences) {
        if (s.empty()) continue;
        if (!pieces.empty()) {
            const std::string joined = pieces.back() + " " + s;
            if (estimate_frames(joined, reference_text, reference_frames, 1.0f) <= piece_frames) {
                pieces.back() = joined;
                continue;
            }
        }
        pieces.push_back(s);
    }
    if (pieces.empty()) pieces.push_back(text);
    return pieces;
}

} // namespace llama_voice
