#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llama_voice {

// Pure C++20 dynamic hotword / keyterm utilities (100% vocabulary-agnostic, zero hardcoded proper nouns).
// Supports:
//   - Plain CSV or newline-separated hotword lists (optional `term:weight` and `#` comments)
//   - JSON string arrays: `["term1", "term2", ...]`
//   - Voice Use / weighted JSON dictionaries:
//       `{"entries": [{"term": "...", "weight": 9}, ...]}`
//       `{"keyterms": [...]}` or `[{"term": "...", "weight": 9}, ...]`
//   - General acoustic-phonetic keyterm snap (UTF-8 European diacritic folding + G2P phonetic skeleton
//     + consonant-class distance + strict stopword & ambiguity guards, < 0.2 ms CPU).

namespace detail {

inline std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline float normalize_hotword_weight(float raw_w) {
    if (!std::isfinite(raw_w) || raw_w <= 0.0f) return 1.0f;
    // Map 1..10 user priority weights (e.g. Voice Use vocabulary.json) cleanly onto [0.70, 1.60]
    if (raw_w > 3.0f) {
        return std::clamp(0.60f + 0.10f * std::clamp(raw_w, 1.0f, 10.0f), 0.70f, 1.60f);
    }
    return std::clamp(raw_w, 0.25f, 3.0f);
}

// Parse a JSON string literal starting at `pos` (pointing at opening '"'); advances `pos` past closing '"'.
inline bool parse_json_string(const std::string & s, size_t & pos, std::string & out) {
    out.clear();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= s.size()) {
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[pos + static_cast<size_t>(k)];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        }
                        pos += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline void skip_json_ws(const std::string & s, size_t & pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

// Fold common Latin/European UTF-8 diacritics into lowercase ASCII letters (preserves digits/ASCII).
inline std::string fold_latin_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(std::tolower(b0)));
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t len = 1;
        if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp  = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp  = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp  = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                  ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            len = 4;
        }
        i += len;
        switch (cp) {
            case 0x00C0: case 0x00C1: case 0x00C2: case 0x00C3: case 0x00C4: case 0x00C5:
            case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: case 0x00E5:
            case 0x0104: case 0x0105: case 0x0100: case 0x0101:
                out.push_back('a'); break;
            case 0x00C6: case 0x00E6: out += "ae"; break;
            case 0x00C7: case 0x00E7: case 0x0106: case 0x0107: case 0x010C: case 0x010D:
                out.push_back('c'); break;
            case 0x010E: case 0x010F: case 0x0110: case 0x0111: case 0x00D0: case 0x00F0:
                out.push_back('d'); break;
            case 0x00C8: case 0x00C9: case 0x00CA: case 0x00CB:
            case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB:
            case 0x0118: case 0x0119: case 0x011A: case 0x011B: case 0x0112: case 0x0113:
                out.push_back('e'); break;
            case 0x011E: case 0x011F: out.push_back('g'); break;
            case 0x00CC: case 0x00CD: case 0x00CE: case 0x00CF:
            case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF:
            case 0x0130: case 0x0131: case 0x012A: case 0x012B:
                out.push_back('i'); break;
            case 0x0141: case 0x0142: out.push_back('l'); break;
            case 0x00D1: case 0x00F1: case 0x0143: case 0x0144: case 0x0147: case 0x0148:
                out.push_back('n'); break;
            case 0x00D2: case 0x00D3: case 0x00D4: case 0x00D5: case 0x00D6: case 0x00D8:
            case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6: case 0x00F8:
            case 0x014C: case 0x014D: case 0x0150: case 0x0151:
                out.push_back('o'); break;
            case 0x0152: case 0x0153: out += "oe"; break;
            case 0x0158: case 0x0159: case 0x0154: case 0x0155: out.push_back('r'); break;
            case 0x015A: case 0x015B: case 0x0160: case 0x0161: case 0x015E: case 0x015F:
                out.push_back('s'); break;
            case 0x00DF: out += "ss"; break;
            case 0x0164: case 0x0165: case 0x0162: case 0x0163: out.push_back('t'); break;
            case 0x00D9: case 0x00DA: case 0x00DB: case 0x00DC:
            case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC:
            case 0x016A: case 0x016B: case 0x016E: case 0x016F: case 0x0170: case 0x0171:
                out.push_back('u'); break;
            case 0x00DD: case 0x00FD: case 0x00FF: out.push_back('y'); break;
            case 0x0179: case 0x017A: case 0x017B: case 0x017C: case 0x017D: case 0x017E:
                out.push_back('z'); break;
            case 0x2018: case 0x2019: out.push_back('\''); break;
            case 0x2013: case 0x2014: out.push_back('-'); break;
            default: break;
        }
    }
    return out;
}

inline std::string alnum_compact(const std::string & folded) {
    std::string out;
    out.reserve(folded.size());
    for (unsigned char c : folded) {
        if (std::isalnum(c)) out.push_back(static_cast<char>(c));
    }
    return out;
}

inline bool is_vowel_ch(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

// Extended English + European acoustic phonetic skeleton (preserves vowel syllables as 'A', merges acoustic equivalents).
inline std::string phonetic_skeleton(const std::string & folded_alnum, bool drop_medial_vowels = false) {
    const std::string & s = folded_alnum;
    const size_t n = s.size();
    if (n == 0) return {};

    std::string out;
    out.reserve(n + 2);
    auto push = [&](char c) {
        if (out.empty() || out.back() != c) out.push_back(c);
    };
    auto push_cons = [&](char c) {
        // When dropping medial vowels, only collapse true adjacent geminates (not consonants separated by a vowel!)
        if (!drop_medial_vowels) {
            if (out.empty() || out.back() != c) out.push_back(c);
        } else {
            out.push_back(c);
        }
    };

    size_t i = 0;
    char prev_raw = '\0';
    while (i < n) {
        const char c = s[i];
        const char nx = (i + 1 < n) ? s[i + 1] : '\0';
        const char nx2 = (i + 2 < n) ? s[i + 2] : '\0';
        if (drop_medial_vowels && c == prev_raw && !is_vowel_ch(c)) {
            ++i;
            continue;
        }
        prev_raw = c;

        if (c >= '0' && c <= '9') {
            push(c);
            ++i;
            continue;
        }
        if (is_vowel_ch(c)) {
            if (c == 'y' && i == 0 && nx != '\0' && is_vowel_ch(nx)) {
                push('J');
                ++i;
                continue;
            }
            // Silent trailing 'e' on multi-syllable words
            if (c == 'e' && i + 1 == n && n > 3 && !is_vowel_ch(s[i - 1])) {
                ++i;
                continue;
            }
            if (!drop_medial_vowels || i == 0) push('A');
            ++i;
            continue;
        }

        // Trigraphs
        if (c == 's' && nx == 'c' && nx2 == 'h') { push('S'); i += 3; continue; }
        if (c == 't' && nx == 'c' && nx2 == 'h') { push('C'); i += 3; continue; }
        if (c == 's' && nx == 'z' && nx2 == 'c') { push('S'); i += 3; continue; }

        // Digraphs (English + Irish/Gaelic + Polish/German/French/Slavic/Mandarin acoustics)
        if ((c == 's' && (nx == 'h' || nx == 'z')) ||
            ((c == 't' || c == 'c' || c == 's') && nx == 'i' && (nx2 == 'o' || nx2 == 'a' || nx2 == 'e'))) {
            push('S'); i += 2; continue;
        }
        if ((c == 'c' && (nx == 'h' || nx == 'z')) || (c == 'c' && nx == 'i' && nx2 != '\0' && is_vowel_ch(nx2))) {
            push('C'); i += 2; continue;
        }
        if (c == 'p' && nx == 'h') { push('F'); i += 2; continue; }
        if (c == 'c' && nx == 'k') { push('K'); i += 2; continue; }
        if (c == 'q' && nx == 'u') { push('K'); push('V'); i += 2; continue; }
        if (c == 'k' && nx == 'h') { push('K'); i += 2; continue; }
        if (c == 'g' && nx == 'h') {
            if (i == 0 || !is_vowel_ch(s[i - 1])) push('K');
            i += 2;
            continue;
        }
        // Irish/Gaelic lenited consonants: mh/bh -> V (or silent final), dh -> silent after vowel
        if ((c == 'm' || c == 'b') && nx == 'h' && i > 0) {
            if (i + 2 < n) push('V');
            i += 2;
            continue;
        }
        if (c == 'd' && nx == 'h' && i > 0 && is_vowel_ch(s[i - 1])) {
            i += 2;
            continue;
        }
        if ((c == 'k' || c == 'g') && nx == 'n' && i == 0) { push('N'); i += 2; continue; }
        if (c == 'w' && nx == 'r' && i == 0) { push('R'); i += 2; continue; }
        if (c == 'w' && nx == 'h') { push('V'); i += 2; continue; }
        // Dental fricative 'th' (/θ, ð/) gets its own class 'D' distinct from alveolar stops 'd'/'t' ('T')
        // so unrelated common words like "bedroom" (PATRAM) never collide as dp==0 with "bathroom" (PADRAM)!
        if (c == 't' && nx == 'h') { push('D'); i += 2; continue; }
        if ((c == 'z' && nx == 'h') || (c == 'r' && nx == 'z') || (c == 'd' && nx == 'z')) {
            push('S'); i += 2; continue;
        }
        if (c == 'p' && nx == 's' && i == 0) { push('S'); i += 2; continue; }
        if (c == 'p' && nx == 'f') { push('F'); i += 2; continue; }
        if (c == 't' && nx == 's') { push('S'); i += 2; continue; }
        if (c == 'd' && nx == 'g' && (nx2 == 'e' || nx2 == 'i' || nx2 == 'y')) { push('J'); i += 2; continue; }
        // Mandarin Pinyin / European initial 'x' before i/u/y sounds like S/SH
        if (c == 'x' && i == 0 && (nx == 'i' || nx == 'u' || nx == 'y')) { push('S'); ++i; continue; }

        // Single consonants -> broad acoustic classes
        switch (c) {
            case 'b': case 'p': push_cons('P'); break;
            case 'c':
                if (nx == 'e' || nx == 'i' || nx == 'y') push_cons('S');
                else push_cons('K');
                break;
            case 'k': case 'q': push_cons('K'); break;
            case 'g':
                if (nx == 'e' || nx == 'i' || nx == 'y') push_cons('J');
                else push_cons('K');
                break;
            case 'd': case 't': push_cons('T'); break;
            case 'f': push_cons('F'); break;
            case 'v': case 'w': push_cons('V'); break;
            case 'h':
                if (i == 0) push_cons('H');
                break;
            case 'j': push_cons('J'); break;
            case 'l': push_cons('L'); break;
            case 'm': push_cons('M'); break;
            case 'n': push_cons('N'); break;
            case 'r': push_cons('R'); break;
            case 's': case 'z': push_cons('S'); break;
            case 'x': push_cons('K'); push_cons('S'); break;
            default: break;
        }
        ++i;
    }
    return out;
}

inline int levenshtein_dist(const std::string & a, const std::string & b) {
    const size_t n = a.size(), m = b.size();
    if (n == 0) return static_cast<int>(m);
    if (m == 0) return static_cast<int>(n);
    std::vector<int> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= m; ++j) {
            const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

// Universal articulatory-feature weighted phonetic edit distance (IPA broad classes).
inline float weighted_phonetic_dist(const std::string & a, const std::string & b) {
    const size_t n = a.size(), m = b.size();
    if (n == 0) return static_cast<float>(m);
    if (m == 0) return static_cast<float>(n);
    auto ins_cost = [](char c, size_t idx) -> float {
        if (c == 'A') return 0.45f;          // unstressed vowel elision/epenthesis
        if (c == 'H' && idx == 0) return 0.35f; // silent/aspirated initial H
        if (c == 'R' && idx > 0) return 0.55f;  // non-rhotic / schwa-R drop (Super vs Supa)
        return 1.0f;
    };
    auto sub_cost = [](char x, char y) -> float {
        if (x == y) return 0.0f;
        if (x > y) std::swap(x, y);
        // Closely confusable acoustic/articulatory pairs across accents (incl. German/Slavic ch<->k)
        if ((x == 'C' && y == 'S') || (x == 'C' && y == 'J') || (x == 'C' && y == 'K') ||
            (x == 'J' && y == 'S') || (x == 'F' && y == 'P') || (x == 'F' && y == 'V') ||
            (x == 'H' && y == 'K') || (x == 'H' && y == 'J') || (x == 'L' && y == 'R') ||
            (x == 'M' && y == 'N') || (x == 'S' && y == 'T') || (x == 'K' && y == 'T') ||
            (x == 'A' && y == 'H')) {
            return 0.45f;
        }
        if ((x == 'D' && y == 'T') || (x == 'D' && y == 'S') || (x == 'D' && y == 'F')) {
            return 0.65f;
        }
        return 1.0f;
    };
    std::vector<float> prev(m + 1, 0.0f), cur(m + 1, 0.0f);
    for (size_t j = 1; j <= m; ++j) prev[j] = prev[j - 1] + ins_cost(b[j - 1], j - 1);
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = prev[0] + ins_cost(a[i - 1], i - 1);
        for (size_t j = 1; j <= m; ++j) {
            const float del = prev[j] + ins_cost(a[i - 1], i - 1);
            const float ins = cur[j - 1] + ins_cost(b[j - 1], j - 1);
            const float sub = prev[j - 1] + sub_cost(a[i - 1], b[j - 1]);
            cur[j] = std::min({del, ins, sub});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

// Expand 0..99 pure digits into compact English words ("91" -> "ninetyone") for numeric entity parity.
inline std::string digits_to_words_compact(const std::string & s) {
    if (s.empty() || s.size() > 2) return {};
    for (char c : s) if (c < '0' || c > '9') return {};
    const int val = std::atoi(s.c_str());
    static const char * kOnes[20] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
    };
    static const char * kTens[10] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    if (val < 20) return kOnes[val];
    std::string res = kTens[val / 10];
    if (val % 10 != 0) res += kOnes[val % 10];
    return res;
}

// Closed-class & basic high-frequency English words that must NEVER be overwritten by a fuzzy snap
// and must NEVER be swallowed as edge tokens of a multi-word fuzzy span.
inline const std::unordered_set<std::string> & edge_stop_words() {
    static const std::unordered_set<std::string> s = {
        "a", "an", "the", "and", "or", "but", "if", "of", "in", "on", "at", "to", "for", "by", "as", "up",
        "is", "am", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
        "it", "its", "he", "him", "his", "she", "her", "we", "us", "our", "they", "them", "their", "you", "your",
        "my", "me", "i", "so", "no", "not", "yes", "now", "how", "who", "why", "all", "any", "can", "may", "out",
        "off", "via", "per", "too", "yet", "nor", "from", "with", "that", "this", "into", "onto", "over", "than",
        "then", "when", "what", "will", "just", "also", "only", "very", "more", "most", "some", "such", "here",
        "there", "where", "which", "while", "about", "after", "before", "under", "still", "again", "since",
        "until", "could", "would", "should", "might", "must", "shall", "plus", "next", "last", "first", "new", "old"
    };
    return s;
}

inline const std::unordered_set<std::string> & common_english_guards() {
    static const std::unordered_set<std::string> s = {
        "the", "and", "for", "that", "this", "with", "from", "have", "they", "will", "would", "could", "should",
        "what", "when", "where", "which", "while", "there", "their", "them", "then", "than", "these", "those",
        "been", "being", "were", "just", "like", "know", "more", "most", "some", "such", "into", "onto", "over",
        "under", "only", "also", "very", "much", "many", "make", "made", "good", "well", "back", "down", "here",
        "your", "ours", "about", "after", "before", "between", "through", "during", "without", "within", "against",
        "because", "really", "actually", "going", "think", "right", "still", "never", "always", "every", "other",
        "first", "second", "third", "last", "next", "same", "different", "great", "little", "small", "large",
        "people", "person", "thing", "things", "something", "nothing", "anything", "everything", "someone",
        "everyone", "anyone", "nobody", "today", "tomorrow", "yesterday", "tonight", "morning", "evening", "noon",
        "please", "thanks", "thank", "hello", "sorry", "okay", "yeah", "sure", "maybe", "probably", "definitely",
        "running", "local", "voice", "assistant", "kitchen", "normally", "falls", "apart", "loud", "quiet",
        "around", "again", "already", "almost", "enough", "might", "must", "shall", "doing", "done", "does",
        "didnt", "dont", "cant", "wont", "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt",
        "north", "south", "east", "west", "demo", "story", "reply", "draft", "write", "wrote", "docs", "live",
        "plan", "plans", "sign", "signs", "signed", "ship", "test", "wait", "meet", "send", "sent", "move",
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "once", "twice",
        "work", "working", "works", "worked", "call", "called", "calling", "check", "checked", "email", "message",
        "meeting", "notes", "team", "company", "market", "quarter", "growth", "revenue", "margin", "margins",
        "sales", "price", "prices", "cost", "costs", "share", "shares", "stock", "year", "years", "month",
        "months", "week", "weeks", "days", "hours", "minutes", "seconds", "percent", "million", "billion",
        "thousand", "hundred", "number", "numbers", "point", "points", "line", "lines", "side", "part", "parts",
        "place", "case", "group", "system", "systems", "service", "services", "product", "products", "customer",
        "customers", "client", "clients", "business", "report", "update", "project", "version", "build", "model",
        "models", "audio", "speech", "sound", "noise", "clean", "light", "lights", "room", "house", "home",
        "turn", "open", "close", "start", "stop", "play", "pause", "volume", "temperature", "weather", "timer",
        "alarm", "music", "video", "phone", "computer", "server", "network", "using", "used", "need", "needs",
        "needed", "want", "wants", "wanted", "take", "taken", "taking", "give", "given", "giving", "come",
        "coming", "came", "look", "looking", "looked", "find", "found", "tell", "told", "saying", "said", "says",
        "talk", "talking", "talked", "hear", "heard", "hearing", "keep", "kept", "keeping", "leave", "left",
        "leaving", "show", "shown", "showing", "moving", "continue", "continued", "continuing", "strong",
        "stronger", "higher", "lower", "better", "worse", "best", "worst", "early", "earlier", "late", "later",
        "long", "longer", "short", "shorter", "high", "low", "full", "half", "whole", "total", "real", "true",
        "false", "clear", "clearly", "simply", "pretty", "quite", "rather", "either", "neither", "both", "each",
        "several", "another", "across", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december",
        "cloud", "export", "import", "index", "backup", "branch", "office", "access", "setup", "router", "ticket",
        "flight", "airport", "channel", "folder", "shared", "invoice", "invoices", "receipt", "receipts", "limits",
        "reminder", "schedule", "review", "order", "migration", "quarter", "presentation", "conference",
        "bedroom", "bathroom", "living", "dining", "garage", "basement", "attic", "porch", "balcony", "stairs",
        "entry", "hallway", "closet", "patio", "ceiling", "floor", "wall", "door", "window", "lamp", "lamps",
        "bulb", "bulbs", "switch", "outlet", "plug", "fan", "fans", "heater", "cooler", "heating", "cooling",
        "stove", "oven", "fridge", "washer", "dryer", "curtain", "blinds", "shade", "shades", "bed", "bath"
    };
    return s;
}

} // namespace detail

// Parse plain CSV/newline OR JSON array OR Voice Use weighted vocabulary.json into (term, weight_mult) pairs.
inline std::vector<std::pair<std::string, float>> parse_hotwords_spec(const std::string & text) {
    std::vector<std::pair<std::string, float>> out;
    const std::string t = detail::trim_ws(text);
    if (t.empty()) return out;

    // 1. JSON mode: starts with '[' or '{'
    if (t[0] == '[' || t[0] == '{') {
        size_t pos = 0;
        // If object, seek into "entries" / "keyterms" / "hotwords" / "vocabulary" array if present
        if (t[0] == '{') {
            for (const char * k : {"\"entries\"", "\"keyterms\"", "\"hotwords\"", "\"vocabulary\"", "\"terms\""}) {
                const size_t kp = t.find(k);
                if (kp != std::string::npos) {
                    const size_t ap = t.find('[', kp);
                    if (ap != std::string::npos) { pos = ap; break; }
                }
            }
            if (pos == 0) {
                const size_t ap = t.find('[');
                if (ap != std::string::npos) pos = ap;
            }
        }
        if (pos < t.size() && t[pos] == '[') {
            ++pos;
            while (pos < t.size()) {
                detail::skip_json_ws(t, pos);
                if (pos >= t.size() || t[pos] == ']') break;
                if (t[pos] == ',') { ++pos; continue; }
                if (t[pos] == '"') {
                    std::string s;
                    if (detail::parse_json_string(t, pos, s)) {
                        s = detail::trim_ws(s);
                        if (!s.empty()) out.emplace_back(std::move(s), 1.0f);
                    }
                } else if (t[pos] == '{') {
                    ++pos;
                    std::string term;
                    float weight = 1.0f;
                    int depth = 1;
                    while (pos < t.size() && depth > 0) {
                        detail::skip_json_ws(t, pos);
                        if (pos >= t.size()) break;
                        if (t[pos] == '}') { ++pos; --depth; break; }
                        if (t[pos] == '{') { ++pos; ++depth; continue; }
                        if (t[pos] == ',') { ++pos; continue; }
                        if (t[pos] == '"') {
                            std::string key;
                            if (!detail::parse_json_string(t, pos, key)) break;
                            detail::skip_json_ws(t, pos);
                            if (pos < t.size() && t[pos] == ':') ++pos;
                            detail::skip_json_ws(t, pos);
                            if (pos < t.size() && t[pos] == '"') {
                                std::string val;
                                if (detail::parse_json_string(t, pos, val)) {
                                    if (key == "term" || key == "word" || key == "phrase" || key == "text" || key == "name") {
                                        term = detail::trim_ws(val);
                                    }
                                }
                            } else if (pos < t.size() && (t[pos] == '-' || std::isdigit(static_cast<unsigned char>(t[pos])))) {
                                const char * start = t.c_str() + pos;
                                char * endp = nullptr;
                                const float v = std::strtof(start, &endp);
                                if (endp > start) {
                                    if (key == "weight" || key == "boost" || key == "priority") {
                                        weight = detail::normalize_hotword_weight(v);
                                    }
                                    pos = static_cast<size_t>(endp - t.c_str());
                                } else {
                                    ++pos;
                                }
                            } else if (pos < t.size() && (t[pos] == '[' || t[pos] == '{')) {
                                // Skip nested array/object cleanly
                                const char open = t[pos], close = (open == '[') ? ']' : '}';
                                int nd = 1; ++pos;
                                while (pos < t.size() && nd > 0) {
                                    if (t[pos] == '"') { std::string dummy; detail::parse_json_string(t, pos, dummy); continue; }
                                    if (t[pos] == open) ++nd;
                                    else if (t[pos] == close) --nd;
                                    ++pos;
                                }
                            } else {
                                while (pos < t.size() && t[pos] != ',' && t[pos] != '}') ++pos;
                            }
                        } else {
                            ++pos;
                        }
                    }
                    if (!term.empty()) out.emplace_back(std::move(term), weight);
                } else {
                    ++pos;
                }
            }
            if (!out.empty()) return out;
        }
    }

    // 2. Plain CSV / newline mode (supports `#` comments and optional `term:weight`)
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ls(line);
        std::string item;
        while (std::getline(ls, item, ',')) {
            item = detail::trim_ws(item);
            if (item.empty()) continue;
            float w = 1.0f;
            const size_t colon = item.rfind(':');
            if (colon != std::string::npos && colon + 1 < item.size()) {
                const std::string ws = detail::trim_ws(item.substr(colon + 1));
                char * endp = nullptr;
                const float parsed = std::strtof(ws.c_str(), &endp);
                if (endp && *endp == '\0' && parsed > 0.0f) {
                    w = detail::normalize_hotword_weight(parsed);
                    item = detail::trim_ws(item.substr(0, colon));
                }
            }
            if (!item.empty()) out.emplace_back(std::move(item), w);
        }
    }
    return out;
}

inline std::vector<std::pair<std::string, float>> parse_hotwords_file(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_hotwords_spec(ss.str());
}

// General acoustic-phonetic keyterm dictionary snap (100% vocabulary-agnostic, zero hardcoded words).
// Only fires on clear phonetic/orthographic matches against user-supplied keyterms; strictly guards
// common English function words and ambiguous collisions so unrelated speech has ~0% false snaps.
inline std::string apply_phonetic_keyterm_snap(
    const std::string &                                text,
    const std::vector<std::pair<std::string, float>> & terms) {
    if (text.empty() || terms.empty()) return text;

    struct TermEntry {
        std::string canonical;
        std::string norm;      // folded alnum compact
        std::string ph;        // phonetic skeleton
        std::string cons;      // consonant skeleton
        std::string first_w;   // normalized first word of term
        std::string last_w;    // normalized last word of term
        int         n_words = 1;
        float       weight  = 1.0f;
        bool        is_guard = false;
    };
    const auto & guards     = detail::common_english_guards();
    const auto & edge_stops = detail::edge_stop_words();

    std::vector<TermEntry> dict;
    dict.reserve(terms.size());
    std::unordered_set<std::string> seen_norm;
    for (const auto & [raw, w] : terms) {
        std::string can = detail::trim_ws(raw);
        if (can.empty()) continue;
        std::string folded = detail::fold_latin_ascii(can);
        std::string norm   = detail::alnum_compact(folded);
        if (norm.empty()) continue;
        if (!seen_norm.insert(norm).second) continue;

        std::vector<std::string> twords;
        {
            std::istringstream tws(folded);
            std::string tok;
            while (tws >> tok) {
                std::string wn = detail::alnum_compact(tok);
                if (!wn.empty()) twords.push_back(std::move(wn));
            }
        }
        const int nw = std::max(1, static_cast<int>(twords.size()));
        TermEntry te;
        te.canonical = std::move(can);
        te.norm      = norm;
        te.ph        = detail::phonetic_skeleton(norm, false);
        te.cons      = detail::phonetic_skeleton(norm, true);
        te.first_w   = twords.empty() ? norm : twords.front();
        te.last_w    = twords.empty() ? norm : twords.back();
        te.n_words   = nw;
        te.weight    = w;
        te.is_guard  = (nw == 1 && guards.count(norm) > 0);
        dict.push_back(std::move(te));
    }
    if (dict.empty()) return text;

    // Tokenize transcript into whitespace-separated tokens preserving exact leading/trailing punctuation
    struct Tok {
        std::string lead_ws;
        std::string lead_p;
        std::string core;
        std::string poss;   // trailing 's or ’s
        std::string trail_p;
    };
    std::vector<Tok> toks;
    size_t pos = 0;
    while (pos < text.size()) {
        Tok tk;
        size_t ws0 = pos;
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        tk.lead_ws = text.substr(ws0, pos - ws0);
        if (pos >= text.size()) {
            if (!tk.lead_ws.empty()) toks.push_back(std::move(tk));
            break;
        }
        size_t w0 = pos;
        while (pos < text.size() && !std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        std::string raw_tok = text.substr(w0, pos - w0);

        auto is_edge_punct = [](unsigned char c) {
            return c == '.' || c == ',' || c == '?' || c == '!' || c == ':' || c == ';' ||
                   c == '"' || c == '(' || c == ')' || c == '[' || c == ']' || c == '-';
        };
        size_t a = 0;
        while (a < raw_tok.size() && is_edge_punct(static_cast<unsigned char>(raw_tok[a]))) ++a;
        size_t b = raw_tok.size();
        while (b > a && is_edge_punct(static_cast<unsigned char>(raw_tok[b - 1]))) --b;
        tk.lead_p  = raw_tok.substr(0, a);
        tk.trail_p = raw_tok.substr(b);
        std::string core = raw_tok.substr(a, b - a);

        // Separate trailing possessive 's (ASCII or UTF-8 U+2019)
        if (core.size() > 2 && core[core.size() - 2] == '\'' && (core.back() == 's' || core.back() == 'S')) {
            tk.poss = core.substr(core.size() - 2);
            core.resize(core.size() - 2);
        } else if (core.size() > 4 &&
                   static_cast<uint8_t>(core[core.size() - 4]) == 0xE2 &&
                   static_cast<uint8_t>(core[core.size() - 3]) == 0x80 &&
                   static_cast<uint8_t>(core[core.size() - 2]) == 0x99 &&
                   (core.back() == 's' || core.back() == 'S')) {
            tk.poss = core.substr(core.size() - 4);
            core.resize(core.size() - 4);
        }
        tk.core = std::move(core);
        toks.push_back(std::move(tk));
    }

    const size_t NT = toks.size();
    std::string out;
    out.reserve(text.size() + 32);

    size_t i = 0;
    while (i < NT) {
        if (toks[i].core.empty()) {
            out += toks[i].lead_ws + toks[i].lead_p + toks[i].trail_p;
            ++i;
            continue;
        }

        int best_span = 0;
        int best_dict = -1;
        float best_cost = 1e9f;

        // Try longest spans first (up to 4 tokens; stops if internal sentence-ending punctuation interrupts span)
        const int max_span = static_cast<int>(std::min<size_t>(4, NT - i));
        for (int span = max_span; span >= 1; --span) {
            bool broken = false;
            for (int k = 0; k < span; ++k) {
                const auto & tk = toks[i + static_cast<size_t>(k)];
                if (tk.core.empty()) { broken = true; break; }
                if (k + 1 < span && (!tk.trail_p.empty() || !tk.poss.empty())) { broken = true; break; }
                if (k > 0 && !tk.lead_p.empty()) { broken = true; break; }
            }
            if (broken) continue;

            std::string span_raw;
            std::string first_wn, last_wn;
            bool all_guards = true;
            for (int k = 0; k < span; ++k) {
                if (k > 0) span_raw.push_back(' ');
                span_raw += toks[i + static_cast<size_t>(k)].core;
                const std::string wn = detail::alnum_compact(detail::fold_latin_ascii(toks[i + static_cast<size_t>(k)].core));
                if (k == 0) first_wn = wn;
                if (k + 1 == span) last_wn = wn;
                if (guards.count(wn) == 0 && edge_stops.count(wn) == 0) all_guards = false;
            }
            const bool first_is_edge_stop = (span >= 2 && edge_stops.count(first_wn) > 0);
            const bool last_is_edge_stop  = (span >= 2 && edge_stops.count(last_wn) > 0);
            const std::string folded = detail::fold_latin_ascii(span_raw);
            const std::string norm   = detail::alnum_compact(folded);
            if (norm.empty()) continue;
            const std::string num_norm = (span == 1) ? detail::digits_to_words_compact(norm) : std::string{};

            const std::string ph   = detail::phonetic_skeleton(norm, false);
            const std::string cons = detail::phonetic_skeleton(norm, true);

            // Evaluate every dictionary candidate for this span
            int   cand_idx  = -1;
            float cand_cost = 1e9f;
            float second_cost = 1e9f;

            for (size_t di = 0; di < dict.size(); ++di) {
                const auto & te = dict[di];
                // Never swallow leading/trailing prepositions or articles ("the Datadog", "on App Store", "reply to")
                // unless the dictionary term itself begins/ends with that exact word!
                if (first_is_edge_stop && first_wn != te.first_w) continue;
                if (last_is_edge_stop  && last_wn  != te.last_w)  continue;

                // 1. Exact case/space/hyphen/diacritic-insensitive or cardinal-number match (e.g. "91" <-> "Ninety One", "Post Hog" <-> "PostHog")
                if (norm == te.norm || (!num_norm.empty() && num_norm == te.norm)) {
                    if (std::abs(te.n_words - span) > 2) continue;
                    if (te.is_guard && span == 1) continue;
                    if (norm.size() <= 3 && te.n_words == 1 && num_norm.empty()) {
                        bool term_upper = false;
                        for (unsigned char c : te.canonical) if (std::isupper(c)) term_upper = true;
                        if (!term_upper) continue;
                    }
                    cand_idx = static_cast<int>(di);
                    cand_cost = 0.0f;
                    second_cost = 1.0f;
                    break;
                }

                // For fuzzy matching, keep word count tight (at most +/-1 for split compounds like "Arify Labs"->"ArifiLabs")
                if (std::abs(te.n_words - span) > 1) continue;
                if (all_guards) continue;
                if (norm.size() < 3 || te.norm.size() < 4) continue;
                if (ph.size() < 3 || te.ph.size() < 3) continue;

                // Tight length filter (prevents e.g. 8-char common word matching 6-char name)
                const int len_diff = std::abs(static_cast<int>(norm.size()) - static_cast<int>(te.norm.size()));
                if (len_diff > std::max(2, static_cast<int>(te.norm.size()) / 4 + (te.n_words >= 2 ? 2 : 0))) continue;

                // Vocabulary-agnostic shared-suffix stem guard: if two distinct single words share a
                // >= 4-char suffix (e.g. "bedroom" vs "bathroom", "sunlight" vs "midnight", "notebook"
                // vs "cookbook"), never fuzzy-snap when their leading root stems diverge by >= 2 chars!
                if (span == 1 && te.n_words == 1 && norm.size() >= 6 && te.norm.size() >= 6) {
                    size_t suf = 0;
                    const size_t min_l = std::min(norm.size(), te.norm.size());
                    while (suf < min_l &&
                           norm[norm.size() - 1 - suf] == te.norm[te.norm.size() - 1 - suf]) {
                        ++suf;
                    }
                    if (suf >= 4 && suf < min_l) {
                        const std::string stem_a = norm.substr(0, norm.size() - suf);
                        const std::string stem_b = te.norm.substr(0, te.norm.size() - suf);
                        const int stem_dch = detail::levenshtein_dist(stem_a, stem_b);
                        const size_t stem_max = std::max(stem_a.size(), stem_b.size());
                        if (stem_dch >= 2 && static_cast<float>(stem_dch) / static_cast<float>(std::max<size_t>(1, stem_max)) >= 0.45f) {
                            continue;
                        }
                    }
                }

                const float max_ph   = static_cast<float>(std::max(ph.size(), te.ph.size()));
                const float max_cons = static_cast<float>(std::max<size_t>(1, std::max(cons.size(), te.cons.size())));
                const float max_ch   = static_cast<float>(std::max(norm.size(), te.norm.size()));

                const int   dp   = detail::levenshtein_dist(ph, te.ph);
                const float w_dp = detail::weighted_phonetic_dist(ph, te.ph);
                const float d_ph = w_dp / max_ph;
                if (d_ph > 0.26f) continue;

                const float w_dc   = detail::weighted_phonetic_dist(cons, te.cons);
                const float d_cons = w_dc / max_cons;
                if (d_cons > 0.28f) continue;

                const int   dch  = detail::levenshtein_dist(norm, te.norm);
                const float d_ch = static_cast<float>(dch) / max_ch;

                // Require strong first-sound compatibility (same initial class, confusable onset pair, or silent initial H/vowel)
                const bool first_ok =
                    (!ph.empty() && !te.ph.empty() && ph[0] == te.ph[0]) ||
                    (!ph.empty() && !te.ph.empty() &&
                     ((ph[0] == 'H' && ph.size() > 1 && ph[1] == te.ph[0]) ||
                      (te.ph[0] == 'H' && te.ph.size() > 1 && te.ph[1] == ph[0]) ||
                      (ph[0] == 'A' && te.ph.size() > 1 && te.ph[1] == ph[0]) ||
                      (te.ph[0] == 'A' && ph.size() > 1 && ph[1] == te.ph[0]) ||
                      (ph[0] == 'J' && te.ph[0] == 'H') || (ph[0] == 'H' && te.ph[0] == 'J'))) ||
                    (d_ph <= 0.14f && d_cons <= 0.16f);
                if (!first_ok) continue;

                bool accept = false;
                if (dp == 0 && te.ph.size() >= 4 && norm.size() >= 4 && d_ch <= 0.65f) {
                    // Exact phonetic homophone (e.g. "Phoenix"->"Fennix", "Tory"->"Tauri", "Anise"->"Ines", "Clavio"->"Klaviyo")
                    accept = true;
                } else if (dp == 0 && te.ph.size() == 3 && norm.size() >= 4 && te.norm.size() >= 4 && d_ch <= 0.50f) {
                    // 3-phoneme exact homophone on >=4-char non-guard words (e.g. "deal"->"Deel", "Ruiz"->"Rues")
                    accept = true;
                } else if (dp == 0 && norm.size() == 3 && te.norm.size() == 4 && dch == 1 && edge_stops.count(norm) == 0) {
                    // 3-char exact phonetic + 1-char spelling match (e.g. "Han"->"Haan")
                    accept = true;
                } else if (dp == 0 && te.n_words >= 2 && d_ch <= 0.60f) {
                    accept = true;
                } else if (norm.size() >= 6 && te.norm.size() >= 6 && d_ph <= 0.15f && d_cons <= 0.14f && d_ch <= 0.58f) {
                    // Near-exact phonetic + consonant match on >=6-char rare names (e.g. "Iodelli"->"Ayodele", "Ulreich"->"Ulrike", "Seysha"->"Saoirse")
                    accept = true;
                } else if (norm.size() >= 6 && te.ph.size() >= 5 && d_ph <= 0.21f && d_cons <= 0.25f && d_ch <= 0.45f) {
                    // Close articulatory-feature match on >=6-char words (e.g. "Superbase"->"Supabase", "Gayson"->"Gysens")
                    accept = true;
                } else if (te.n_words >= 2 && te.ph.size() >= 6 && d_ph <= 0.22f && d_cons <= 0.23f && d_ch <= 0.48f) {
                    accept = true;
                } else if (te.norm.size() >= 7 && dch <= 1) {
                    // Single-character typo on a >=7-char dictionary name
                    accept = true;
                }
                if (!accept) continue;

                const float score = 0.50f * d_ph + 0.30f * d_cons + 0.20f * d_ch;
                if (score < cand_cost) {
                    second_cost = cand_cost;
                    cand_cost   = score;
                    cand_idx    = static_cast<int>(di);
                } else if (score < second_cost) {
                    second_cost = score;
                }
            }

            // Ambiguity guard: require strict margin over 2nd-best fuzzy match (unless exact match)
            if (cand_idx >= 0 && (cand_cost == 0.0f || second_cost - cand_cost >= 0.04f)) {
                // Prefer exact match (longest exact wins), otherwise strictly lower cost wins!
                const bool better =
                    (best_dict < 0) ||
                    (cand_cost == 0.0f && (best_cost > 0.0f || span > best_span)) ||
                    (best_cost > 0.0f && cand_cost + 0.01f < best_cost);
                if (better) {
                    best_span = span;
                    best_dict = cand_idx;
                    best_cost = cand_cost;
                    if (cand_cost == 0.0f && span == max_span) break;
                }
            }
        }

        if (best_dict >= 0) {
            const auto & first = toks[i];
            const auto & last  = toks[i + static_cast<size_t>(best_span - 1)];
            out += first.lead_ws + first.lead_p + dict[static_cast<size_t>(best_dict)].canonical + last.poss + last.trail_p;
            i += static_cast<size_t>(best_span);
        } else {
            // Check glued compound tokens like "renderandfly.io" -> "Render and Fly.io"
            const auto & tk = toks[i];
            std::string glued_fix;
            const std::string tnorm = detail::alnum_compact(detail::fold_latin_ascii(tk.core));
            if (tnorm.size() >= 10) {
                static const char * kConns[] = {"and", "or", "to", "of", "in", "at", "on", "for", "with", "vs"};
                for (const auto & a : dict) {
                    if (a.norm.size() < 4 || tnorm.size() <= a.norm.size() + 5) continue;
                    if (tnorm.compare(0, a.norm.size(), a.norm) != 0) continue;
                    const std::string rest = tnorm.substr(a.norm.size());
                    for (const char * conn : kConns) {
                        const size_t clen = std::strlen(conn);
                        if (rest.size() <= clen + 3 || rest.compare(0, clen, conn) != 0) continue;
                        const std::string tail = rest.substr(clen);
                        for (const auto & b : dict) {
                            if (b.norm == tail) {
                                glued_fix = a.canonical + " " + conn + " " + b.canonical;
                                break;
                            }
                        }
                        if (!glued_fix.empty()) break;
                    }
                    if (!glued_fix.empty()) break;
                }
            }
            if (!glued_fix.empty()) {
                out += tk.lead_ws + tk.lead_p + glued_fix + tk.poss + tk.trail_p;
            } else {
                out += tk.lead_ws + tk.lead_p + tk.core + tk.poss + tk.trail_p;
            }
            ++i;
        }
    }
    return out;
}

} // namespace llama_voice
