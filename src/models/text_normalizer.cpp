#include "llama_voice/text_normalizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llama_voice {

namespace {

constexpr const char * kOnes[20] = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
};

constexpr const char * kTens[10] = {
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
};

std::string under_1000(int n) {
    std::string out;
    if (n >= 100) {
        out += kOnes[n / 100];
        out += " hundred";
        n %= 100;
        if (n > 0) out += " ";
    }
    if (n >= 20) {
        out += kTens[n / 10];
        if (n % 10 > 0) {
            out += " ";
            out += kOnes[n % 10];
        }
    } else if (n > 0 || out.empty()) {
        out += kOnes[n];
    }
    return out;
}

std::string digits_spelled(const std::string & digits) {
    std::string out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0) out += ' ';
        const int d = digits[i] - '0';
        out += (d >= 0 && d <= 9) ? kOnes[d] : "";
    }
    return out;
}

std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_all_digits(const std::string & s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

bool is_all_upper_alpha(const std::string & s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!(c >= 'A' && c <= 'Z')) return false;
    }
    return true;
}

bool is_all_alpha(const std::string & s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isalpha(c)) return false;
    }
    return true;
}

std::string spell_letters(const std::string & s, bool plural_s = false) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0) out += ' ';
        out += static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
    }
    if (plural_s && !out.empty()) out += "'s";
    return out;
}

// Determine whether an unseen 2-5 letter ALL-CAPS token should be spelled letter-by-letter
// rather than pronounced as a word (e.g. MQTT, HBM, TDP, VRM, GRPC, SFTP, RTSP, VLAN, BGP).
bool looks_like_unpronounceable_initialism(const std::string & up) {
    if (up.size() < 2 || up.size() > 5 || !is_all_upper_alpha(up)) return false;
    // Common short English ALL-CAPS words (emphasis/headings) that should NEVER be spelled
    static const std::unordered_set<std::string> kKeepWords = {
        "THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "ARE", "WAS", "HAS", "HAD", "CAN", "MAY",
        "OUT", "OFF", "NOW", "NEW", "OLD", "BIG", "TOP", "HOT", "LOW", "RUN", "SET", "GET", "ADD",
        "YES", "NO", "OK", "HI", "BY", "TO", "IN", "ON", "AT", "OF", "OR", "AS", "IF", "UP", "GO",
        "DO", "SO", "WE", "HE", "ME", "MY", "US", "IS", "IT", "BE", "AN", "AM",
        "STOP", "WAIT", "HOLD", "DONE", "PASS", "FAIL", "WARN", "INFO", "LIVE", "FREE", "FAST",
        "REAL", "FULL", "ZERO", "PURE", "ONLY", "OPEN", "NEXT", "LAST", "BEST", "GOOD", "HIGH",
        "NOTE", "READ", "HELP", "TEST", "MODE", "AUTO", "CORE", "DATA", "CODE", "TIME", "HOME",
        "ROOM", "PORT", "HOST", "USER", "NAME", "FILE", "PATH", "SIZE", "COST", "RATE", "GAIN",
        "LOSS", "PEAK", "CLIP", "WAKE", "PLAY", "MUTE", "LOUD", "SOFT", "WARM", "COOL", "DARK",
        "NASA", "NATO", "RAM", "ROM", "WIFI", "LASER", "RADAR", "SCUBA", "BLOB", "CRON", "PING",
        "GREP", "BASH", "RUST", "NODE", "DEMO", "YOLO", "FOMO", "GIF", "AJAX", "SOAP", "REST",
        "DART", "PERL", "RUBY", "JAVA", "LISP", "WASM", "BASS", "ECHO", "NOVA", "IRIS", "APEX",
        "AURA", "LUNA", "VIVA", "ZETA", "BETA", "MEGA", "GIGA", "TERA", "NANO", "PICO", "KILO",
        "MILLI", "MICRO", "MONO", "DUAL", "QUAD", "OCTA", "META", "HULU", "ROKU", "SONY", "BOSE",
        "DYSON", "TESLA", "APPLE", "LINUX", "MACOS", "WIN", "PRO", "MAX", "AIR", "MINI", "PLUS",
        "ULTRA", "SUPER", "HYPER", "TURBO", "SMART", "CLEAN", "RAW", "DRY", "WET", "MIX", "SUB",
        "END", "LOG", "MAP", "KEY", "TAG", "BIT", "HEX", "BIN", "OPT", "AVG", "MIN", "SUM", "ERR",
        "DAY", "MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN", "JAN", "FEB", "MAR", "APR", "JUN",
        "JUL", "AUG", "SEP", "OCT", "NOV", "DEC", "WHY", "HOW", "WHO", "USE", "TRY", "FIX", "WIN",
    };
    if (kKeepWords.count(up)) return false;

    int vowels = 0;
    for (char c : up) {
        if (c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U' || c == 'Y') ++vowels;
    }
    if (vowels == 0) return true; // e.g. HBM, TDP, VRM, BGP, SNMP, GRPC, RTSP, SFTP, NVCC, RND
    if (up.size() >= 3 && vowels == 1 && (up.back() == 'Y' || up.front() == 'X' || up.find("QQ") != std::string::npos)) {
        return true;
    }
    // Impossible English onset pairs (e.g. VL-, MQ-, BT-, DN-, HT-, FT-, MT-, RT-, PT-, CT-, GT-, DT-)
    if (up.size() >= 3) {
        const char c0 = up[0], c1 = up[1];
        auto is_v = [](char ch) {
            return ch == 'A' || ch == 'E' || ch == 'I' || ch == 'O' || ch == 'U' || ch == 'Y';
        };
        if (!is_v(c0) && !is_v(c1)) {
            static const std::unordered_set<std::string> kValidOnsets = {
                "BL", "BR", "CH", "CL", "CR", "DR", "DW", "FL", "FR", "GH", "GL", "GN", "GR",
                "KN", "PH", "PL", "PR", "PS", "QU", "RH", "SC", "SH", "SK", "SL", "SM", "SN",
                "SP", "SQ", "ST", "SW", "TH", "TR", "TW", "WH", "WR",
            };
            std::string onset;
            onset.push_back(c0);
            onset.push_back(c1);
            if (!kValidOnsets.count(onset)) return true;
        }
    }
    return false;
}

// Strip Markdown formatting & normalize UTF-8 punctuation / math / prosody pauses
std::string clean_prose_and_unicode(const std::string & text) {
    // Pass 1: Markdown link [label](url) -> label, inline code backticks, bold/italic markers
    std::string md;
    md.reserve(text.size() + 32);
    for (size_t i = 0; i < text.size(); ) {
        // Markdown link: [label](http...) or [label](file://...)
        if (text[i] == '[') {
            const size_t close_b = text.find(']', i + 1);
            if (close_b != std::string::npos && close_b + 1 < text.size() && text[close_b + 1] == '(') {
                const size_t close_p = text.find(')', close_b + 2);
                if (close_p != std::string::npos && close_p - close_b < 240) {
                    md += text.substr(i + 1, close_b - i - 1);
                    i = close_p + 1;
                    continue;
                }
            }
        }
        // Inline code backtick
        if (text[i] == '`') {
            ++i;
            continue;
        }
        // Markdown headings at start of line: "### Title" -> "Title"
        if ((i == 0 || text[i - 1] == '\n') && text[i] == '#') {
            size_t j = i;
            while (j < text.size() && text[j] == '#') ++j;
            if (j < text.size() && text[j] == ' ') {
                i = j + 1;
                continue;
            }
        }
        // Markdown list bullets at start of line: "- item" or "* item"
        if ((i == 0 || text[i - 1] == '\n') && (text[i] == '-' || text[i] == '*') &&
            i + 1 < text.size() && text[i + 1] == ' ') {
            if (!md.empty() && md.back() != '.' && md.back() != '!' && md.back() != '?' && md.back() != ',') {
                md += ". ";
            }
            i += 2;
            continue;
        }
        // Markdown **bold** / __bold__
        if ((text[i] == '*' || text[i] == '_') && i + 1 < text.size() && text[i + 1] == text[i]) {
            i += 2;
            continue;
        }
        // Single *italic* wrapping non-space text (avoid touching "2 * 3")
        if (text[i] == '*') {
            const bool prev_space = (i == 0 || std::isspace(static_cast<unsigned char>(text[i - 1])) ||
                                     text[i - 1] == '(' || text[i - 1] == '"');
            const bool next_space = (i + 1 >= text.size() || std::isspace(static_cast<unsigned char>(text[i + 1])));
            if (!(prev_space && next_space)) {
                ++i;
                continue;
            }
        }
        // Newline between lines: insert pause if previous line lacked terminal punctuation
        if (text[i] == '\n' || text[i] == '\r') {
            while (!md.empty() && md.back() == ' ') md.pop_back();
            if (!md.empty()) {
                const char last = md.back();
                if (last != '.' && last != '!' && last != '?' && last != ',' && last != ';' && last != ':') {
                    md += ". ";
                } else {
                    md += ' ';
                }
            }
            ++i;
            continue;
        }
        md.push_back(text[i++]);
    }

    // Pass 2: Unicode punctuation, symbols, and parenthetical pause shaping (preserving phone area codes!)
    std::string out;
    out.reserve(md.size() + 32);
    for (size_t i = 0; i < md.size(); ) {
        const uint8_t b0 = static_cast<uint8_t>(md[i]);
        // UTF-8 3-byte sequences: E2 80 xx (smart quotes, dashes, ellipsis), E2 86 92 (→),
        // E2 82 AC (€), E2 89 A4 (≤), E2 89 A5 (≥), E2 89 A0 (≠), E2 89 88 (≈)
        if (b0 == 0xE2 && i + 2 < md.size()) {
            const uint8_t b1 = static_cast<uint8_t>(md[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(md[i + 2]);
            if (b1 == 0x80) {
                if (b2 == 0x98 || b2 == 0x99) { out += '\''; i += 3; continue; } // ‘ ’
                if (b2 == 0x9C || b2 == 0x9D) { out += '"';  i += 3; continue; } // “ ”
                if (b2 == 0x93) {
                    // En-dash directly between digits is a numeric/year range (e.g. "1800–1850", "65–66 million")
                    if (i > 0 && std::isdigit(static_cast<unsigned char>(md[i - 1])) &&
                        i + 3 < md.size() && std::isdigit(static_cast<unsigned char>(md[i + 3]))) {
                        out += '-';
                    } else {
                        out += ", ";
                    }
                    i += 3;
                    continue;
                }
                if (b2 == 0x94) { out += ", "; i += 3; continue; } // —
                if (b2 == 0xA6) { out += "..."; i += 3; continue; }              // …
            }
            if (b1 == 0x86 && b2 == 0x92) { out += " to "; i += 3; continue; }   // →
            if (b1 == 0x82 && b2 == 0xAC) { out += "EUR_SYM"; i += 3; continue; } // € sentinel
            if (b1 == 0x89 && b2 == 0xA4) { out += " less than or equal to "; i += 3; continue; } // ≤
            if (b1 == 0x89 && b2 == 0xA5) { out += " greater than or equal to "; i += 3; continue; } // ≥
            if (b1 == 0x89 && b2 == 0xA0) { out += " not equal to "; i += 3; continue; } // ≠
            if (b1 == 0x89 && b2 == 0x88) { out += " about "; i += 3; continue; } // ≈
            if (b1 == 0x88 && b2 == 0x9A) { out += " square root of "; i += 3; continue; } // √
            if (b1 == 0x88 && b2 == 0x9E) { out += " infinity "; i += 3; continue; } // ∞
        }
        // UTF-8 2-byte Greek math symbols: α (CE B1), β (CE B2), π (CF 80), Ω (CE A9)
        if (b0 == 0xCE && i + 1 < md.size()) {
            const unsigned char b1 = static_cast<unsigned char>(md[i + 1]);
            if (b1 == 0xB1) { out += " alpha "; i += 2; continue; }
            if (b1 == 0xB2) { out += " beta ";  i += 2; continue; }
            if (b1 == 0xA9) { out += " ohms ";  i += 2; continue; }
        }
        if (b0 == 0xCF && i + 1 < md.size() && static_cast<unsigned char>(md[i + 1]) == 0x80) {
            out += " pi "; i += 2; continue;
        }
        // UTF-8 2-byte sequences: ° (C2 B0), ± (C2 B1), ² (C2 B2), ³ (C2 B3), £ (C2 A3), µ (C2 B5), × (C3 97)
        if (b0 == 0xC2 && i + 1 < md.size()) {
            const unsigned char b1 = static_cast<unsigned char>(md[i + 1]);
            if (b1 == 0xB2) { out += " squared"; i += 2; continue; }
            if (b1 == 0xB3) { out += " cubed";   i += 2; continue; }
        }
        if (b0 == 0xC2 && i + 1 < md.size()) {
            const uint8_t b1 = static_cast<uint8_t>(md[i + 1]);
            if (b1 == 0xA3) { out += "GBP_SYM"; i += 2; continue; } // £ sentinel
            if (b1 == 0xB0) {
                if (i + 2 < md.size() && (md[i + 2] == 'F' || md[i + 2] == 'f')) {
                    out += " degrees Fahrenheit";
                    i += 3;
                    continue;
                }
                if (i + 2 < md.size() && (md[i + 2] == 'C' || md[i + 2] == 'c')) {
                    out += " degrees Celsius";
                    i += 3;
                    continue;
                }
                out += " degrees";
                i += 2;
                continue;
            }
            if (b1 == 0xB1) { out += " plus or minus "; i += 2; continue; }
            if (b1 == 0xB5 && i + 2 < md.size() && (md[i + 2] == 's' || md[i + 2] == 'S')) {
                out += "us";
                i += 3;
                continue;
            }
        }
        if (b0 == 0xC3 && i + 1 < md.size() && static_cast<uint8_t>(md[i + 1]) == 0x97) {
            if (!out.empty() && std::isdigit(static_cast<unsigned char>(out.back()))) {
                out += 'x';
            } else {
                out += " times ";
            }
            i += 2;
            continue;
        }
        // ASCII arrows, C++, exponents & comparison operators
        if (b0 == '+' && i + 2 < md.size() && md[i + 1] == '/' && md[i + 2] == '-') {
            out += " plus or minus "; i += 3; continue;
        }
        if ((b0 == 'C' || b0 == 'c') && i + 2 < md.size() && md[i + 1] == '+' && md[i + 2] == '+' &&
            (i == 0 || !std::isalnum(static_cast<unsigned char>(md[i - 1])))) {
            out += "C plus plus";
            if (i + 3 < md.size() && std::isdigit(static_cast<unsigned char>(md[i + 3]))) out += ' ';
            i += 3; continue;
        }
        if (b0 == '=' && i + 1 < md.size() && md[i + 1] == '>') { out += " implies "; i += 2; continue; }
        if (b0 == '^' && i + 1 < md.size() && std::isdigit(static_cast<unsigned char>(md[i + 1]))) {
            size_t j = i + 1;
            while (j < md.size() && std::isdigit(static_cast<unsigned char>(md[j]))) ++j;
            const std::string exp_s = md.substr(i + 1, j - (i + 1));
            if (exp_s == "2") out += " squared";
            else if (exp_s == "3") out += " cubed";
            else out += " to the power of " + exp_s;
            i = j; continue;
        }
        if ((b0 == 's' || b0 == 'S') && i + 5 <= md.size() &&
            to_lower_ascii(md.substr(i, 5)) == "sqrt(" &&
            (i == 0 || !std::isalnum(static_cast<unsigned char>(md[i - 1])))) {
            const size_t close = md.find(')', i + 5);
            if (close != std::string::npos && close > i + 5 && close - (i + 5) <= 24) {
                out += "square root of " + md.substr(i + 5, close - (i + 5));
                i = close + 1; continue;
            }
        }
        if (b0 == '-' && i + 1 < md.size() && md[i + 1] == '>') { out += " to "; i += 2; continue; }
        if (b0 == '>' && i + 1 < md.size() && md[i + 1] == '=') { out += " greater than or equal to "; i += 2; continue; }
        if (b0 == '<' && i + 1 < md.size() && md[i + 1] == '=') { out += " less than or equal to "; i += 2; continue; }
        if (b0 == '!' && i + 1 < md.size() && md[i + 1] == '=') { out += " not equal to "; i += 2; continue; }
        if (b0 == '=' && i + 1 < md.size() && md[i + 1] == '=') { out += " equals "; i += 2; continue; }
        if (b0 == '>' && (i == 0 || md[i - 1] == ' ')) {
            if (i + 1 < md.size() && (std::isdigit(static_cast<unsigned char>(md[i + 1])) || md[i + 1] == ' ' || md[i + 1] == '$')) {
                out += " greater than ";
                ++i;
                continue;
            }
        }
        if (b0 == '<' && (i == 0 || md[i - 1] == ' ')) {
            if (i + 1 < md.size() && (std::isdigit(static_cast<unsigned char>(md[i + 1])) || md[i + 1] == ' ' || md[i + 1] == '$')) {
                out += " less than ";
                ++i;
                continue;
            }
        }
        // Preserve phone area codes like "(415) 555-0192" as a single token "415-555-0192"
        if (b0 == '(' && i + 5 < md.size() &&
            std::isdigit(static_cast<unsigned char>(md[i + 1])) &&
            std::isdigit(static_cast<unsigned char>(md[i + 2])) &&
            std::isdigit(static_cast<unsigned char>(md[i + 3])) &&
            md[i + 4] == ')') {
            size_t j = i + 5;
            while (j < md.size() && md[j] == ' ') ++j;
            if (j + 7 < md.size() &&
                std::isdigit(static_cast<unsigned char>(md[j])) &&
                std::isdigit(static_cast<unsigned char>(md[j + 1])) &&
                std::isdigit(static_cast<unsigned char>(md[j + 2])) &&
                md[j + 3] == '-' &&
                std::isdigit(static_cast<unsigned char>(md[j + 4])) &&
                std::isdigit(static_cast<unsigned char>(md[j + 5])) &&
                std::isdigit(static_cast<unsigned char>(md[j + 6])) &&
                std::isdigit(static_cast<unsigned char>(md[j + 7]))) {
                out += md.substr(i + 1, 3);
                out += '-';
                out += md.substr(j, 8);
                i = j + 8;
                continue;
            }
        }
        // Parentheses: insert natural comma breath around non-empty parenthetical clauses
        if (b0 == '(') {
            const size_t close_p = md.find(')', i + 1);
            if (close_p != std::string::npos && close_p > i + 1) {
                while (!out.empty() && out.back() == ' ') out.pop_back();
                if (!out.empty() && out.back() != ',' && out.back() != '.' && out.back() != '!' &&
                    out.back() != '?' && out.back() != ';' && out.back() != ':') {
                    out += ", ";
                } else if (!out.empty()) {
                    out += ' ';
                }
                ++i;
                continue;
            }
            ++i;
            continue;
        }
        if (b0 == ')') {
            const bool next_is_punct = (i + 1 < md.size() &&
                (md[i + 1] == '.' || md[i + 1] == ',' || md[i + 1] == '!' || md[i + 1] == '?' ||
                 md[i + 1] == ';' || md[i + 1] == ':'));
            const bool next_is_end = (i + 1 >= md.size());
            if (!next_is_punct && !next_is_end) {
                out += ',';
            }
            ++i;
            continue;
        }
        // Drop brackets/braces cleanly
        if (b0 == '[' || b0 == ']' || b0 == '{' || b0 == '}') {
            ++i;
            continue;
        }
        out.push_back(md[i++]);
    }
    return out;
}

enum class YearMode {
    Never,
    ModernOnly,    // 1900..2099
    AnyHistorical, // 1000..2099
};

std::string speak_year(int year) {
    if (year >= 2000 && year <= 2009) {
        return "two thousand" + (year == 2000 ? std::string("") : " " + std::string(kOnes[year - 2000]));
    }
    if (year >= 2010 && year <= 2099) {
        return "twenty " + under_1000(year - 2000);
    }
    if (year >= 1000 && year <= 1009) {
        return "one thousand" + (year == 1000 ? std::string("") : " " + std::string(kOnes[year - 1000]));
    }
    if (year >= 1010 && year <= 1999) {
        const int hi = year / 100;
        const int lo = year % 100;
        if (lo == 0) return std::string(kOnes[hi]) + " hundred";
        if (lo < 10) return std::string(kOnes[hi]) + " oh " + std::string(kOnes[lo]);
        return std::string(kOnes[hi]) + " " + under_1000(lo);
    }
    return TextNormalizer::int_to_words(year);
}

const char * decade_tens_plural(int tens) {
    switch (tens) {
        case 0:  return "hundreds";
        case 10: return "tens";
        case 20: return "twenties";
        case 30: return "thirties";
        case 40: return "forties";
        case 50: return "fifties";
        case 60: return "sixties";
        case 70: return "seventies";
        case 80: return "eighties";
        case 90: return "nineties";
        default: return nullptr;
    }
}

std::string speak_decade(int year_decade) {
    if (year_decade == 2000) return "two thousands";
    if (year_decade >= 2010 && year_decade <= 2090 && (year_decade % 10) == 0) {
        if (const char * p = decade_tens_plural(year_decade - 2000)) {
            return std::string("twenty ") + p;
        }
    }
    if (year_decade >= 1100 && year_decade <= 1990 && (year_decade % 10) == 0) {
        const int hi = year_decade / 100;
        const int lo = year_decade % 100;
        if (const char * p = decade_tens_plural(lo)) {
            return std::string(kOnes[hi]) + " " + p;
        }
    }
    return {};
}

const char * month_name(int m) {
    static constexpr const char * kMonths[13] = {
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    return (m >= 1 && m <= 12) ? kMonths[m] : nullptr;
}

const char * lookup_month_abbr(const std::string & low, bool had_dot, bool followed_by_day) {
    static const std::unordered_map<std::string, const char *> kFullOrAbbr = {
        {"jan", "January"}, {"feb", "February"}, {"mar", "March"}, {"apr", "April"},
        {"jun", "June"}, {"jul", "July"}, {"aug", "August"}, {"sep", "September"},
        {"sept", "September"}, {"oct", "October"}, {"nov", "November"}, {"dec", "December"},
        {"january", "January"}, {"february", "February"}, {"march", "March"}, {"april", "April"},
        {"may", "May"}, {"june", "June"}, {"july", "July"}, {"august", "August"},
        {"september", "September"}, {"october", "October"}, {"november", "November"}, {"december", "December"},
    };
    auto it = kFullOrAbbr.find(low);
    if (it == kFullOrAbbr.end()) return nullptr;
    // Short 3-letter words ("mar", "may") only expand when dotted or followed by a day number
    if (low.size() <= 4 && !had_dot && !followed_by_day) return nullptr;
    return it->second;
}

struct UnitInfo {
    const char * singular;
    const char * plural;
};

const UnitInfo * lookup_unit(const std::string & raw_unit, bool allow_single_letter) {
    const std::string low = to_lower_ascii(raw_unit);
    if (raw_unit == "W") {
        static constexpr UnitInfo kW{"watt", "watts"};
        return &kW;
    }
    if (raw_unit == "s" && allow_single_letter) {
        static constexpr UnitInfo kS{"second", "seconds"};
        return &kS;
    }
    if (raw_unit == "g" && allow_single_letter) {
        static constexpr UnitInfo kG{"gram", "grams"};
        return &kG;
    }
    if (low == "x" && allow_single_letter) {
        static constexpr UnitInfo kX{"times", "times"};
        return &kX;
    }
    if (raw_unit == "ML") {
        return nullptr; // Keep uppercase "ML" (Machine Learning) distinct from "ml" / "mL"
    }
    static const std::unordered_map<std::string, UnitInfo> kUnits = {
        {"ms",   {"millisecond", "milliseconds"}},
        {"us",   {"microsecond", "microseconds"}},
        {"ns",   {"nanosecond", "nanoseconds"}},
        {"sec",  {"second", "seconds"}},
        {"secs", {"second", "seconds"}},
        {"min",  {"minute", "minutes"}},
        {"mins", {"minute", "minutes"}},
        {"hr",   {"hour", "hours"}},
        {"hrs",  {"hour", "hours"}},
        {"hz",   {"hertz", "hertz"}},
        {"khz",  {"kilohertz", "kilohertz"}},
        {"mhz",  {"megahertz", "megahertz"}},
        {"ghz",  {"gigahertz", "gigahertz"}},
        {"kb",   {"kilobyte", "kilobytes"}},
        {"mb",   {"megabyte", "megabytes"}},
        {"gb",   {"gigabyte", "gigabytes"}},
        {"tb",   {"terabyte", "terabytes"}},
        {"kib",  {"kibibyte", "kibibytes"}},
        {"mib",  {"mebibyte", "mebibytes"}},
        {"gib",  {"gibibyte", "gibibytes"}},
        {"tib",  {"tebibyte", "tebibytes"}},
        {"db",   {"decibel", "decibels"}},
        {"dbfs", {"decibel full scale", "decibels full scale"}},
        {"kw",   {"kilowatt", "kilowatts"}},
        {"mw",   {"milliwatt", "milliwatts"}},
        {"mm",   {"millimeter", "millimeters"}},
        {"cm",   {"centimeter", "centimeters"}},
        {"km",   {"kilometer", "kilometers"}},
        {"kg",   {"kilogram", "kilograms"}},
        {"mg",   {"milligram", "milligrams"}},
        {"ml",   {"milliliter", "milliliters"}},
        {"kcal", {"kilocalorie", "kilocalories"}},
        {"lb",   {"pound", "pounds"}},
        {"lbs",  {"pound", "pounds"}},
        {"oz",   {"ounce", "ounces"}},
        {"ft",   {"foot", "feet"}},
        {"mph",  {"mile per hour", "miles per hour"}},
        {"kph",  {"kilometer per hour", "kilometers per hour"}},
        {"km/h", {"kilometer per hour", "kilometers per hour"}},
        {"km/hr", {"kilometer per hour", "kilometers per hour"}},
        {"m/s",  {"meter per second", "meters per second"}},
        {"kbps", {"kilobit per second", "kilobits per second"}},
        {"mbps", {"megabit per second", "megabits per second"}},
        {"gbps", {"gigabit per second", "gigabits per second"}},
        {"mb/s", {"megabyte per second", "megabytes per second"}},
        {"gb/s", {"gigabyte per second", "gigabytes per second"}},
        {"fps",  {"frame per second", "frames per second"}},
        {"rpm",  {"revolution per minute", "revolutions per minute"}},
        {"psi",  {"P S I", "P S I"}},
        {"t/s",    {"token per second", "tokens per second"}},
        {"tok/s",  {"token per second", "tokens per second"}},
        {"tops",   {"TOPS", "TOPS"}},
        {"tflops", {"teraflop", "teraflops"}},
        {"gflops", {"gigaflop", "gigaflops"}},
    };
    auto it = kUnits.find(low);
    return (it != kUnits.end()) ? &it->second : nullptr;
}

struct SplitToken {
    std::string pfx;
    std::string core;
    std::string sfx;
    std::string trail_after_dot;
    bool        had_dot = false;
};

SplitToken split_punct(const std::string & raw) {
    SplitToken st;
    size_t lead = 0;
    while (lead < raw.size() && (raw[lead] == '"' || raw[lead] == '\'')) ++lead;
    size_t trail = raw.size();
    while (trail > lead && (raw[trail - 1] == ',' || raw[trail - 1] == ';' || raw[trail - 1] == ':' ||
                            raw[trail - 1] == '!' || raw[trail - 1] == '?' || raw[trail - 1] == '"' ||
                            raw[trail - 1] == '\'')) {
        --trail;
    }
    size_t core_end = trail;
    if (core_end > lead && raw[core_end - 1] == '.') {
        if (core_end >= lead + 3 && raw[core_end - 2] == '.' && raw[core_end - 3] == '.') {
            core_end -= 3;
        } else {
            st.had_dot = true;
            --core_end;
        }
    }
    st.pfx             = raw.substr(0, lead);
    st.core            = raw.substr(lead, core_end - lead);
    st.trail_after_dot = raw.substr(trail);
    st.sfx             = (st.had_dot ? "." : "") + st.trail_after_dot;
    return st;
}

// sign: -1 (minus), 0 (none), +1 (plus), +2 (about / ~)
bool parse_signed_number(const std::string & core, int & sign, std::string & clean_num, size_t & num_end) {
    size_t idx = 0;
    sign = 0;
    if (core.size() > 1 && std::isdigit(static_cast<unsigned char>(core[1]))) {
        if (core[0] == '-') { sign = -1; idx = 1; }
        else if (core[0] == '+') { sign = 1; idx = 1; }
        else if (core[0] == '~') { sign = 2; idx = 1; }
    }
    clean_num.clear();
    bool seen_dot = false;
    num_end = idx;
    while (num_end < core.size()) {
        const char c = core[num_end];
        if (std::isdigit(static_cast<unsigned char>(c))) {
            clean_num.push_back(c);
            ++num_end;
        } else if (c == ',' && num_end + 3 < core.size() &&
                   std::isdigit(static_cast<unsigned char>(core[num_end + 1]))) {
            ++num_end;
        } else if (c == '.' && !seen_dot && num_end + 1 < core.size() &&
                   std::isdigit(static_cast<unsigned char>(core[num_end + 1]))) {
            seen_dot = true;
            clean_num.push_back('.');
            ++num_end;
        } else {
            break;
        }
    }
    return !clean_num.empty();
}

std::string speak_parsed_number(int sign, const std::string & clean_num, YearMode year_mode) {
    std::string spoken;
    if (sign == -1) spoken = "minus ";
    else if (sign == 1) spoken = "plus ";
    else if (sign == 2) spoken = "about ";
    const size_t dot = clean_num.find('.');
    if (dot == std::string::npos) {
        if (clean_num.size() <= 12) {
            const int64_t val = std::stoll(clean_num);
            const bool as_year = (sign == 0 && clean_num.size() == 4) &&
                ((year_mode == YearMode::ModernOnly && val >= 1900 && val <= 2099) ||
                 (year_mode == YearMode::AnyHistorical && val >= 1000 && val <= 2099));
            if (as_year) {
                spoken += speak_year(static_cast<int>(val));
            } else {
                spoken += TextNormalizer::int_to_words(val);
            }
        } else {
            spoken += digits_spelled(clean_num);
        }
    } else {
        const std::string ip = clean_num.substr(0, dot);
        const std::string fp = clean_num.substr(dot + 1);
        spoken += (ip.size() <= 12 ? TextNormalizer::int_to_words(std::stoll(ip)) : digits_spelled(ip));
        spoken += " point " + digits_spelled(fp);
    }
    return spoken;
}

bool is_singular_number(int sign, const std::string & clean_num) {
    return sign == 0 && clean_num == "1";
}

// Speak an IPv4 octet naturally ("192" -> "one ninety two", "127" -> "one twenty seven", "0" -> "zero")
std::string speak_ipv4_octet(int v) {
    if (v >= 100 && v <= 255) {
        const int h = v / 100;
        const int lo = v % 100;
        if (lo == 0) return std::string(kOnes[h]) + " hundred";
        if (lo < 10) return std::string(kOnes[h]) + " oh " + kOnes[lo];
        return std::string(kOnes[h]) + " " + under_1000(lo);
    }
    return under_1000(v);
}

std::string speak_currency_amount(
    const std::string & num_and_scale,
    const char * major_sg,
    const char * major_pl,
    const char * minor_sg,
    const char * minor_pl,
    int sign_prefix,
    std::string & rate_tail) {
    rate_tail.clear();
    std::string body = num_and_scale;
    const size_t sl = body.find('/');
    if (sl != std::string::npos && sl + 1 < body.size()) {
        const std::string r = to_lower_ascii(body.substr(sl + 1));
        static const std::unordered_map<std::string, const char *> kPer = {
            {"hr", "hour"}, {"hour", "hour"}, {"h", "hour"},
            {"mo", "month"}, {"month", "month"}, {"yr", "year"}, {"year", "year"},
            {"day", "day"}, {"wk", "week"}, {"week", "week"}, {"min", "minute"}, {"s", "second"}, {"sec", "second"},
            {"gb", "gigabyte"}, {"tb", "terabyte"}, {"token", "token"}, {"tok", "token"},
        };
        auto it = kPer.find(r);
        if (it != kPer.end()) {
            rate_tail = std::string(" per ") + it->second;
            body = body.substr(0, sl);
        }
    }

    // Scale suffix: k / M / B / T (e.g. $2.5M, $500k, $1.2B)
    const char * scale_word = nullptr;
    if (body.size() >= 2) {
        const char last = body.back();
        if (last == 'k' || last == 'K') { scale_word = "thousand"; body.pop_back(); }
        else if (last == 'M')           { scale_word = "million";  body.pop_back(); }
        else if (last == 'B')           { scale_word = "billion";  body.pop_back(); }
        else if (last == 'T')           { scale_word = "trillion"; body.pop_back(); }
    }

    std::string num;
    for (char c : body) if (c != ',') num.push_back(c);
    if (num.empty()) return {};

    std::string pfx_word;
    if (sign_prefix == -1) pfx_word = "minus ";
    else if (sign_prefix == 1) pfx_word = "plus ";
    else if (sign_prefix == 2) pfx_word = "about ";

    const size_t dot = num.find('.');
    if (scale_word) {
        if (dot == std::string::npos && is_all_digits(num)) {
            return pfx_word + TextNormalizer::int_to_words(std::stoll(num)) + " " + scale_word + " " + major_pl + rate_tail;
        }
        if (dot != std::string::npos && is_all_digits(num.substr(0, dot)) && is_all_digits(num.substr(dot + 1))) {
            return pfx_word + speak_parsed_number(0, num, YearMode::Never) + " " + scale_word + " " + major_pl + rate_tail;
        }
        return {};
    }

    if (dot == std::string::npos && is_all_digits(num)) {
        const int64_t val = std::stoll(num);
        return pfx_word + TextNormalizer::int_to_words(val) + " " + (val == 1 ? major_sg : major_pl) + rate_tail;
    }
    if (dot != std::string::npos) {
        const std::string d_str = num.substr(0, dot);
        const std::string c_str = num.substr(dot + 1);
        if (is_all_digits(d_str) && is_all_digits(c_str) && c_str.size() <= 2) {
            const int64_t major = std::stoll(d_str);
            int64_t minor = std::stoll(c_str);
            if (c_str.size() == 1) minor *= 10;
            if (major == 0 && minor > 0) {
                return pfx_word + TextNormalizer::int_to_words(minor) + " " + (minor == 1 ? minor_sg : minor_pl) + rate_tail;
            }
            std::string res = pfx_word + TextNormalizer::int_to_words(major) + " " + (major == 1 ? major_sg : major_pl);
            if (minor > 0) {
                res += " and " + TextNormalizer::int_to_words(minor) + " " + (minor == 1 ? minor_sg : minor_pl);
            }
            return res + rate_tail;
        }
    }
    return {};
}

// Forward declaration for recursive compound expansion
std::string expand_token_en(const std::string & raw, YearMode year_mode = YearMode::ModernOnly, bool is_last_tok = false);

std::string expand_token_en(const std::string & raw, YearMode year_mode, bool is_last_tok) {
    if (raw.empty()) return raw;

    const SplitToken st = split_punct(raw);
    const std::string & pfx  = st.pfx;
    const std::string & core = st.core;
    const std::string & sfx  = st.sfx;

    if (core.empty()) return raw;

    // 1. Dotted initialisms & abbreviations (U.S., U.S.A., U.K., Ph.D., a.m., p.m., e.g., i.e., Dr., Mr., etc.)
    {
        const std::string full_with_dot = core + (st.had_dot ? "." : "");
        const std::string low_full = to_lower_ascii(full_with_dot);
        static const std::unordered_map<std::string, std::string> kDotted = {
            {"u.s.", "U S"}, {"u.s.a.", "U S A"}, {"u.k.", "U K"}, {"e.u.", "E U"}, {"u.n.", "U N"},
            {"ph.d.", "P H D"}, {"m.d.", "M D"}, {"b.s.", "B S"}, {"m.s.", "M S"}, {"m.b.a.", "M B A"},
            {"a.m.", "A M"}, {"p.m.", "P M"},
            {"b.c.", "B C"}, {"b.c.e.", "B C E"}, {"a.d.", "A D"}, {"c.e.", "C E"},
            {"e.g.", "for example"}, {"i.e.", "that is"},
            {"vs.", "versus"}, {"etc.", "et cetera"}, {"approx.", "approximately"},
            {"mr.", "Mister"}, {"mrs.", "Missus"}, {"ms.", "Miss"}, {"dr.", "Doctor"},
            {"prof.", "Professor"}, {"jr.", "Junior"}, {"sr.", "Senior"},
            {"ave.", "Avenue"}, {"blvd.", "Boulevard"}, {"rd.", "Road"}, {"ln.", "Lane"},
            {"apt.", "Apartment"}, {"dept.", "Department"}, {"inc.", "Incorporated"},
            {"corp.", "Corporation"}, {"ltd.", "Limited"}, {"gov.", "Governor"}, {"sen.", "Senator"},
            {"mon.", "Monday"}, {"tue.", "Tuesday"}, {"tues.", "Tuesday"}, {"wed.", "Wednesday"},
            {"thu.", "Thursday"}, {"thurs.", "Thursday"}, {"fri.", "Friday"}, {"sat.", "Saturday"}, {"sun.", "Sunday"},
            {"jan.", "January"}, {"feb.", "February"}, {"mar.", "March"}, {"apr.", "April"},
            {"aug.", "August"}, {"sep.", "September"}, {"sept.", "September"}, {"oct.", "October"},
            {"nov.", "November"}, {"dec.", "December"},
        };
        auto it = kDotted.find(low_full);
        if (it != kDotted.end()) {
            const std::string end_dot = (st.had_dot && is_last_tok && st.trail_after_dot.empty()) ? "." : "";
            return pfx + it->second + end_dot + st.trail_after_dot;
        }
        // Single-word St. defaults to Saint here (street case handled in multi-token pass!)
        if (st.had_dot && to_lower_ascii(core) == "st") {
            const std::string end_dot = (is_last_tok && st.trail_after_dot.empty()) ? "." : "";
            return pfx + "Saint" + end_dot + st.trail_after_dot;
        }
        // Dotted acronyms without trailing dot (e.g. "U.S" or "Ph.D")
        auto it2 = kDotted.find(low_full + ".");
        if (!st.had_dot && core.find('.') != std::string::npos && it2 != kDotted.end()) {
            return pfx + it2->second + sfx;
        }
    }

    // 2. Symbols: & -> and, @ -> at
    if (core == "&") return pfx + "and" + sfx;
    if (core == "@") return pfx + "at" + sfx;
    if (core == "+") return pfx + "plus" + sfx;
    if (core == "=") return pfx + "equals" + sfx;

    // 2b. Emails (user@domain.tld)
    {
        const size_t at = core.find('@');
        if (at != std::string::npos && at > 0 && at + 3 < core.size() && core.find('.', at + 1) != std::string::npos) {
            std::string user = core.substr(0, at);
            std::string dom  = core.substr(at + 1);
            std::string spoken;
            for (char c : user) spoken += (c == '.' ? " dot " : (c == '_' || c == '-' ? " " : std::string(1, c)));
            spoken += " at ";
            for (char c : dom)  spoken += (c == '.' ? " dot " : (c == '-' ? " " : std::string(1, c)));
            return pfx + spoken + sfx;
        }
    }

    // 2c. URLs & bare domains (https://arifilabs.com/voice, arifilabs.com, localhost:8080)
    {
        std::string url = core;
        bool is_url = false;
        if (url.rfind("https://", 0) == 0) { url = url.substr(8); is_url = true; }
        else if (url.rfind("http://", 0) == 0) { url = url.substr(7); is_url = true; }
        else if (url.rfind("www.", 0) == 0 && url.size() > 6) { is_url = true; }
        if (!is_url) {
            const size_t dot = url.rfind('.');
            if (dot != std::string::npos && dot > 1 && dot + 2 <= url.size()) {
                const std::string tld = to_lower_ascii(url.substr(dot + 1));
                if (tld == "com" || tld == "org" || tld == "net" || tld == "io" || tld == "ai" ||
                    tld == "dev" || tld == "gov" || tld == "edu") {
                    is_url = true;
                }
            }
        }
        if (is_url) {
            if (url.rfind("www.", 0) == 0) url = url.substr(4);
            while (!url.empty() && url.back() == '/') url.pop_back();
            std::string spoken;
            for (size_t i = 0; i < url.size(); ++i) {
                const char c = url[i];
                if (c == '.')      spoken += " dot ";
                else if (c == '/') spoken += " slash ";
                else if (c == ':') spoken += " colon ";
                else if (c == '-' || c == '_') spoken += ' ';
                else               spoken.push_back(c);
            }
            return pfx + spoken + sfx;
        }
    }

    // 2d. Software/project dot-cpp names (llama.cpp, llama-voice.cpp)
    if (core.size() > 4 && core.compare(core.size() - 4, 4, ".cpp") == 0) {
        std::string head = core.substr(0, core.size() - 4);
        for (char & c : head) if (c == '-' || c == '_') c = ' ';
        return pfx + head + " dot C P P" + sfx;
    }

    // 3. Technical compounds & case-sensitive acronyms (C++20, AVX-512, GPU, API, etc.)
    if (core == "C++" || core == "c++") return pfx + "C plus plus" + sfx;
    if (core.size() > 3 && (core.rfind("C++", 0) == 0 || core.rfind("c++", 0) == 0) && is_all_digits(core.substr(3))) {
        return pfx + "C plus plus " + TextNormalizer::int_to_words(std::stoll(core.substr(3))) + sfx;
    }
    if (core == "AVX-512" || core == "AVX512") return pfx + "A V X five twelve" + sfx;
    if (core == "AVX2") return pfx + "A V X two" + sfx;
    if (core == "RDNA3") return pfx + "R D N A three" + sfx;
    if (core == "RDNA4") return pfx + "R D N A four" + sfx;
    if (core == "Q8_0") return pfx + "Q eight zero" + sfx;
    if (core == "Q5_0") return pfx + "Q five zero" + sfx;
    if (core == "Q4_0") return pfx + "Q four zero" + sfx;
    if (core == "Q4_K") return pfx + "Q four K" + sfx;
    if (core == "Q4_K_M") return pfx + "Q four K M" + sfx;
    if (core == "Q5_K_M") return pfx + "Q five K M" + sfx;
    if (core == "Q6_K") return pfx + "Q six K" + sfx;
    if (core == "FP16" || core == "F16") return pfx + "F sixteen" + sfx;
    if (core == "FP32" || core == "F32") return pfx + "F thirty two" + sfx;
    if (core == "BF16") return pfx + "B F sixteen" + sfx;
    if (core == "INT8" || core == "int8") return pfx + "int eight" + sfx;
    if (core == "INT4" || core == "int4") return pfx + "int four" + sfx;
    if (core == "x64") return pfx + "X sixty four" + sfx;
    if (core == "arm64" || core == "ARM64") return pfx + "arm sixty four" + sfx;
    if (core == "x86-64" || core == "x86_64") return pfx + "X eighty six sixty four" + sfx;
    if (core == "WiFi" || core == "Wi-Fi" || core == "WIFI") return pfx + "Wi-Fi" + sfx;
    if (core == "macOS") return pfx + "Mac O S" + sfx;
    if (core == "iOS") return pfx + "I O S" + sfx;
    if (core == "NVMe") return pfx + "N V M E" + sfx;
    if (core == "PCIe") return pfx + "P C I express" + sfx;
    if (core == "gRPC") return pfx + "G R P C" + sfx;
    if (core == "T-Rex" || core == "T-rex" || core == "t-rex") return pfx + "T rex" + sfx;
    if (core == "T-Rex's" || core == "T-rex's" || core == "t-rex's") return pfx + "T rex's" + sfx;
    if (core == "CO2") return pfx + "C O two" + sfx;
    if (core == "CO2e") return pfx + "C O two equivalent" + sfx;
    if (core == "H2O") return pfx + "H two O" + sfx;
    if (core == "O2") return pfx + "O two" + sfx;
    if (core == "N2") return pfx + "N two" + sfx;
    if (core == "CH4") return pfx + "C H four" + sfx;
    if (core == "NO2") return pfx + "N O two" + sfx;
    if (core == "SO2") return pfx + "S O two" + sfx;
    if (core == "PM2.5") return pfx + "P M two point five" + sfx;
    if (core == "PM10") return pfx + "P M ten" + sfx;
    if (core == "3D") return pfx + "three D" + sfx;
    if (core == "2D") return pfx + "two D" + sfx;
    if (core == "4K") return pfx + "four K" + sfx;
    if (core == "8K") return pfx + "eight K" + sfx;
    if (core == "5G") return pfx + "five G" + sfx;
    if (core == "4G") return pfx + "four G" + sfx;
    if (core == "1080p") return pfx + "ten eighty P" + sfx;
    if (core == "720p") return pfx + "seven twenty P" + sfx;
    if (core == "480p") return pfx + "four eighty P" + sfx;

    {
        // Note: Plural initialisms use "'s" (e.g. "A P I's", "G P U's") so TTS G2P NEVER reads
        // "Is" as the verb "is" or "Us" as the pronoun "us"!
        static const std::unordered_map<std::string, std::string> kTechAcronyms = {
            {"CPU", "C P U"}, {"CPUs", "C P U's"},
            {"GPU", "G P U"}, {"GPUs", "G P U's"},
            {"iGPU", "I G P U"}, {"iGPUs", "I G P U's"},
            {"NPU", "N P U"}, {"NPUs", "N P U's"},
            {"TPU", "T P U"}, {"TPUs", "T P U's"},
            {"VRAM", "vee-ram"},
            {"API", "A P I"}, {"APIs", "A P I's"},
            {"HTTP", "H T T P"}, {"HTTPS", "H T T P S"},
            {"TCP", "T C P"}, {"UDP", "U D P"}, {"SSH", "S S H"}, {"SSL", "S S L"}, {"TLS", "T L S"},
            {"DNS", "D N S"}, {"DHCP", "D H C P"}, {"VPN", "V P N"}, {"VPNs", "V P N's"},
            {"URL", "U R L"}, {"URLs", "U R L's"}, {"URI", "U R I"}, {"IP", "I P"}, {"IPs", "I P's"},
            {"MQTT", "M Q T T"}, {"SQL", "S Q L"}, {"HTML", "H T M L"}, {"CSS", "C S S"},
            {"XML", "X M L"}, {"CSV", "C S V"}, {"YAML", "yammel"}, {"JSON", "J son"},
            {"PDF", "P D F"}, {"PDFs", "P D F's"}, {"PNG", "P N G"}, {"SVG", "S V G"}, {"JPEG", "J peg"},
            {"TTS", "T T S"}, {"STT", "S T T"}, {"ASR", "A S R"}, {"OCR", "O C R"}, {"NLP", "N L P"},
            {"WER", "W E R"}, {"RTF", "R T F"}, {"SNR", "S N R"}, {"SDR", "S D R"}, {"MCD", "M C D"},
            {"LLM", "L L M"}, {"LLMs", "L L M's"}, {"RAG", "rag"}, {"ML", "M L"},
            {"DSP", "D S P"}, {"VAD", "V A D"}, {"DAC", "D A C"}, {"AEC", "A E C"}, {"AGC", "A G C"},
            {"PCM", "P C M"}, {"PCM16", "P C M sixteen"}, {"STFT", "S T F T"}, {"FFT", "F F T"},
            {"WAV", "wave"}, {"WAVs", "waves"}, {"MP3", "M P three"}, {"MP3s", "M P three's"},
            {"FLAC", "flack"}, {"SRT", "S R T"}, {"VTT", "V T T"}, {"WS", "web socket"},
            {"TTFA", "time to first audio"}, {"EOS", "end of speech"}, {"RSS", "R S S"},
            {"GGUF", "G G U F"}, {"GGUFs", "G G U F's"}, {"ONNX", "onyx"}, {"ggml", "G G M L"}, {"GGML", "G G M L"},
            {"CUDA", "koo dah"}, {"SIMD", "sim dee"}, {"VNNI", "V N N I"}, {"UMA", "U M A"},
            {"AMD", "A M D"}, {"PC", "P C"}, {"PCs", "P C's"}, {"SSD", "S S D"}, {"SSDs", "S S D's"},
            {"HDD", "H D D"}, {"AI", "A I"}, {"OS", "O S"}, {"KV", "K V"}, {"RVQ", "R V Q"},
            {"CLI", "C L I"}, {"UI", "U I"}, {"GUI", "G U I"}, {"SDK", "S D K"}, {"SDKs", "S D K's"},
            {"USB", "U S B"}, {"HDMI", "H D M I"}, {"LED", "L E D"}, {"LEDs", "L E D's"},
            {"OLED", "O led"}, {"LCD", "L C D"}, {"HDR", "H D R"}, {"RGB", "R G B"},
            {"TV", "T V"}, {"TVs", "T V's"}, {"AC", "A C"}, {"DC", "D C"}, {"HVAC", "H vac"},
            {"RT", "real time"}, {"FPS", "F P S"}, {"RPM", "R P M"},
            {"FBI", "F B I"}, {"CIA", "C I A"}, {"NSA", "N S A"}, {"FDA", "F D A"}, {"CDC", "C D C"},
            {"NBA", "N B A"}, {"NFL", "N F L"}, {"NHL", "N H L"}, {"MLB", "M L B"}, {"UFC", "U F C"},
            {"FAQ", "F A Q"}, {"FAQs", "F A Q's"}, {"FYI", "F Y I"}, {"ETA", "E T A"}, {"DIY", "D I Y"},
            {"VIP", "V I P"}, {"VIPs", "V I P's"}, {"RSVP", "R S V P"}, {"ASAP", "A S A P"},
            {"CEO", "C E O"}, {"CEOs", "C E O's"}, {"CTO", "C T O"}, {"CFO", "C F O"}, {"COO", "C O O"},
            {"LLC", "L L C"}, {"USA", "U S A"}, {"UK", "U K"}, {"EU", "E U"}, {"UN", "U N"},
            {"GPS", "G P S"}, {"ATM", "A T M"}, {"SMS", "S M S"}, {"NFC", "N F C"}, {"QR", "Q R"},
            {"VR", "V R"}, {"AR", "A R"}, {"ID", "I D"}, {"IDs", "I D's"},
            {"UTC", "U T C"}, {"GMT", "G M T"}, {"EST", "E S T"}, {"EDT", "E D T"},
            {"CST", "C S T"}, {"CDT", "C D T"}, {"MST", "M S T"}, {"PST", "P S T"}, {"PDT", "P D T"},
            {"AM", "A M"}, {"PM", "P M"}, {"BIOS", "bye oss"},
            {"BC", "B C"}, {"BCE", "B C E"}, {"AD", "A D"}, {"CE", "C E"},
            {"DNA", "D N A"}, {"RNA", "R N A"}, {"MRI", "M R I"},
        };
        auto it = kTechAcronyms.find(core);
        if (it != kTechAcronyms.end()) {
            return pfx + it->second + sfx;
        }
        // Possessive form of any known acronym (e.g. "CEO's", "FBI's", "GPU's")
        if (core.size() >= 4 && core.compare(core.size() - 2, 2, "'s") == 0) {
            auto itp = kTechAcronyms.find(core.substr(0, core.size() - 2));
            if (itp != kTechAcronyms.end()) {
                return pfx + itp->second + "'s" + sfx;
            }
        }
    }

    // 3b. Unseen ALL-CAPS initialism fallback (e.g. HBM, TDP, VRM, SFTP, RTSP, BGP, VLAN, TDPs)
    if (core.size() >= 2 && core.size() <= 6) {
        std::string base = core;
        bool is_pl = false;
        if (base.size() >= 3 && base.back() == 's' && is_all_upper_alpha(base.substr(0, base.size() - 1))) {
            base.pop_back();
            is_pl = true;
        } else if (base.size() >= 4 && base.compare(base.size() - 2, 2, "'s") == 0 &&
                   is_all_upper_alpha(base.substr(0, base.size() - 2))) {
            base.resize(base.size() - 2);
            is_pl = true;
        }
        if (looks_like_unpronounceable_initialism(base)) {
            return pfx + spell_letters(base, is_pl) + sfx;
        }
    }

    // 4. Version strings: v0.1.0, v0.5.0-rc2, v1.2.0-beta1
    if ((core[0] == 'v' || core[0] == 'V') && core.size() >= 4 && std::isdigit(static_cast<unsigned char>(core[1])) &&
        core.find('.') != std::string::npos) {
        std::string ver_part = core.substr(1);
        std::string tag_part;
        const size_t dash = ver_part.find('-');
        if (dash != std::string::npos) {
            tag_part = ver_part.substr(dash + 1);
            ver_part = ver_part.substr(0, dash);
        }
        bool valid_ver = true;
        std::vector<std::string> parts;
        size_t start = 0;
        while (start <= ver_part.size()) {
            size_t dot = ver_part.find('.', start);
            std::string part = (dot == std::string::npos) ? ver_part.substr(start) : ver_part.substr(start, dot - start);
            if (!is_all_digits(part)) { valid_ver = false; break; }
            parts.push_back(part);
            if (dot == std::string::npos) break;
            start = dot + 1;
        }
        if (valid_ver && parts.size() >= 2) {
            std::string spoken = "version ";
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i > 0) spoken += " point ";
                spoken += TextNormalizer::int_to_words(std::stoll(parts[i]));
            }
            if (!tag_part.empty()) {
                const std::string tlow = to_lower_ascii(tag_part);
                if (tlow.rfind("rc", 0) == 0 && is_all_digits(tlow.substr(2))) {
                    spoken += ", release candidate " + TextNormalizer::int_to_words(std::stoll(tlow.substr(2)));
                } else if (tlow.rfind("beta", 0) == 0 && tlow.size() > 4 && is_all_digits(tlow.substr(4))) {
                    spoken += ", beta " + TextNormalizer::int_to_words(std::stoll(tlow.substr(4)));
                } else if (tlow.rfind("alpha", 0) == 0 && tlow.size() > 5 && is_all_digits(tlow.substr(5))) {
                    spoken += ", alpha " + TextNormalizer::int_to_words(std::stoll(tlow.substr(5)));
                } else {
                    spoken += ", " + expand_token_en(tag_part, YearMode::Never);
                }
            }
            return pfx + spoken + sfx;
        }
    }

    // 4b. ISO Date (YYYY-MM-DD, e.g. 2026-12-08)
    if (core.size() == 10 && core[4] == '-' && core[7] == '-' &&
        is_all_digits(core.substr(0, 4)) && is_all_digits(core.substr(5, 2)) && is_all_digits(core.substr(8, 2))) {
        const int y = std::stoi(core.substr(0, 4));
        const int m = std::stoi(core.substr(5, 2));
        const int d = std::stoi(core.substr(8, 2));
        if (const char * mn = month_name(m); mn && d >= 1 && d <= 31 && y >= 1000 && y <= 2999) {
            return pfx + std::string(mn) + " " + TextNormalizer::ordinal_to_words(d) + ", " + speak_year(y) + sfx;
        }
    }

    // 4c. Phone numbers: NNN-NNN-NNNN or NNN-NNNN
    if (core.size() == 12 && core[3] == '-' && core[7] == '-' &&
        is_all_digits(core.substr(0, 3)) && is_all_digits(core.substr(4, 3)) && is_all_digits(core.substr(8, 4))) {
        return pfx + digits_spelled(core.substr(0, 3)) + ", " +
               digits_spelled(core.substr(4, 3)) + ", " +
               digits_spelled(core.substr(8, 4)) + sfx;
    }
    if (core.size() == 8 && core[3] == '-' &&
        is_all_digits(core.substr(0, 3)) && is_all_digits(core.substr(4, 4))) {
        return pfx + digits_spelled(core.substr(0, 3)) + ", " + digits_spelled(core.substr(4, 4)) + sfx;
    }

    // 4d. IPv4 addresses (e.g. 192.168.1.50, 127.0.0.1)
    if (std::isdigit(static_cast<unsigned char>(core[0])) && core.find('.') != std::string::npos) {
        std::vector<std::string> octs;
        size_t s = 0;
        bool valid_ip = true;
        while (s <= core.size()) {
            const size_t dot = core.find('.', s);
            std::string part = (dot == std::string::npos) ? core.substr(s) : core.substr(s, dot - s);
            if (part.empty() || part.size() > 3 || !is_all_digits(part) || std::stoi(part) > 255) {
                valid_ip = false;
                break;
            }
            octs.push_back(part);
            if (dot == std::string::npos) break;
            s = dot + 1;
        }
        if (valid_ip && octs.size() == 4) {
            std::string spoken;
            for (size_t i = 0; i < 4; ++i) {
                if (i > 0) spoken += " dot ";
                spoken += speak_ipv4_octet(std::stoi(octs[i]));
            }
            return pfx + spoken + sfx;
        }
    }

    // 4e. Currency ranges: $10-$20, $10-20, €20-€30, £5-£10
    {
        const size_t dash = core.find('-', 1);
        if (dash != std::string::npos && dash + 1 < core.size() && core.find('-', dash + 1) == std::string::npos) {
            const std::string lhs = core.substr(0, dash);
            const std::string rhs = core.substr(dash + 1);
            auto try_cur_range = [&](const char * sym, size_t sym_len, const char * maj_pl) -> std::string {
                if (lhs.size() <= sym_len || lhs.compare(0, sym_len, sym) != 0) return {};
                const std::string a_raw = lhs.substr(sym_len);
                const std::string b_raw = (rhs.size() > sym_len && rhs.compare(0, sym_len, sym) == 0)
                                              ? rhs.substr(sym_len)
                                              : rhs;
                std::string a_num, b_num;
                for (char c : a_raw) if (c != ',') a_num.push_back(c);
                for (char c : b_raw) if (c != ',') b_num.push_back(c);
                if (is_all_digits(a_num) && is_all_digits(b_num) && a_num.size() <= 9 && b_num.size() <= 9) {
                    return TextNormalizer::int_to_words(std::stoll(a_num)) + " to " +
                           TextNormalizer::int_to_words(std::stoll(b_num)) + " " + maj_pl;
                }
                return {};
            };
            if (auto r = try_cur_range("$", 1, "dollars"); !r.empty()) return pfx + r + sfx;
            if (auto r = try_cur_range("EUR_SYM", 7, "euros"); !r.empty()) return pfx + r + sfx;
            if (auto r = try_cur_range("GBP_SYM", 7, "pounds"); !r.empty()) return pfx + r + sfx;
        }
    }

    // 5. Currency: $, EUR_SYM (€), GBP_SYM (£) with optional leading sign, scale (k/M/B/T), and rate (/hr, /mo)
    {
        int csign = 0;
        size_t cpos = 0;
        if (core.size() > 1 && (core[0] == '-' || core[0] == '+' || core[0] == '~')) {
            csign = (core[0] == '-') ? -1 : ((core[0] == '+') ? 1 : 2);
            cpos = 1;
        }
        std::string rate_tail;
        if (cpos < core.size() && core[cpos] == '$' && cpos + 1 < core.size()) {
            std::string res = speak_currency_amount(core.substr(cpos + 1), "dollar", "dollars", "cent", "cents", csign, rate_tail);
            if (!res.empty()) return pfx + res + sfx;
        }
        if (core.compare(cpos, 7, "EUR_SYM") == 0 && cpos + 7 < core.size()) {
            std::string res = speak_currency_amount(core.substr(cpos + 7), "euro", "euros", "cent", "cents", csign, rate_tail);
            if (!res.empty()) return pfx + res + sfx;
        }
        if (core.compare(cpos, 7, "GBP_SYM") == 0 && cpos + 7 < core.size()) {
            std::string res = speak_currency_amount(core.substr(cpos + 7), "pound", "pounds", "penny", "pence", csign, rate_tail);
            if (!res.empty()) return pfx + res + sfx;
        }
    }

    // 5b. Hash rank / number: #1, #8, #15
    if (core.size() >= 2 && core[0] == '#' && is_all_digits(core.substr(1)) && core.size() <= 10) {
        return pfx + "number " + TextNormalizer::int_to_words(std::stoll(core.substr(1))) + sfx;
    }

    // 6. Time: H:MM, HH:MM, H:MMam/pm, 7pm, 12am
    {
        std::string tcore = core;
        std::string ampm;
        const std::string tlow = to_lower_ascii(tcore);
        if (tlow.size() >= 3 && (tlow.compare(tlow.size() - 2, 2, "am") == 0 || tlow.compare(tlow.size() - 2, 2, "pm") == 0)) {
            const std::string head = tcore.substr(0, tcore.size() - 2);
            if (!head.empty() && std::isdigit(static_cast<unsigned char>(head.back()))) {
                ampm  = (tlow[tlow.size() - 2] == 'a') ? " A M" : " P M";
                tcore = head;
            }
        }
        const size_t colon = tcore.find(':');
        if (colon != std::string::npos && colon > 0 && colon + 2 < tcore.size()) {
            const std::string hh = tcore.substr(0, colon);
            const std::string mm = tcore.substr(colon + 1);
            if (is_all_digits(hh) && is_all_digits(mm) && hh.size() <= 2 && mm.size() == 2) {
                const int h = std::stoi(hh);
                const int m = std::stoi(mm);
                if (h >= 0 && h <= 24 && m >= 0 && m <= 59) {
                    std::string res = TextNormalizer::int_to_words(h);
                    if (m == 0) {
                        if (ampm.empty()) res += " o'clock";
                    } else if (m < 10) {
                        res += " oh " + TextNormalizer::int_to_words(m);
                    } else {
                        res += " " + TextNormalizer::int_to_words(m);
                    }
                    return pfx + res + ampm + sfx;
                }
            }
        } else if (!ampm.empty() && is_all_digits(tcore) && tcore.size() <= 2) {
            const int h = std::stoi(tcore);
            if (h >= 1 && h <= 12) {
                return pfx + TextNormalizer::int_to_words(h) + ampm + sfx;
            }
        }
    }

    // 7. Percentage: 24%, +15%, -28.6%, 10-20%
    if (core.size() > 1 && core.back() == '%') {
        std::string inner = core.substr(0, core.size() - 1);
        std::string spoken = expand_token_en(inner, YearMode::Never);
        return pfx + spoken + " percent" + sfx;
    }

    // 7b. Slashes: US dates (12/08/2026), fractions (3/4), 24/7, ratios (107/116), word pairs (clean/verbatim)
    {
        const size_t sl1 = core.find('/');
        if (sl1 != std::string::npos && sl1 > 0 && sl1 + 1 < core.size()) {
            const size_t sl2 = core.find('/', sl1 + 1);
            // MM/DD/YYYY date
            if (sl2 != std::string::npos && core.find('/', sl2 + 1) == std::string::npos) {
                const std::string p0 = core.substr(0, sl1);
                const std::string p1 = core.substr(sl1 + 1, sl2 - sl1 - 1);
                const std::string p2 = core.substr(sl2 + 1);
                if (is_all_digits(p0) && is_all_digits(p1) && is_all_digits(p2) && p2.size() == 4) {
                    const int m = std::stoi(p0), d = std::stoi(p1), y = std::stoi(p2);
                    if (const char * mn = month_name(m); mn && d >= 1 && d <= 31 && y >= 1000 && y <= 2999) {
                        return pfx + std::string(mn) + " " + TextNormalizer::ordinal_to_words(d) + ", " + speak_year(y) + sfx;
                    }
                }
            }
            if (sl2 == std::string::npos) {
                const std::string lhs = core.substr(0, sl1);
                const std::string rhs = core.substr(sl1 + 1);
                // Known slash units (km/h, m/s, t/s, MB/s) handled in unit lookup or here
                if (const UnitInfo * ui = lookup_unit(core, false)) {
                    return pfx + std::string(ui->plural) + sfx;
                }
                if (lhs == "24" && rhs == "7") {
                    return pfx + "twenty four seven" + sfx;
                }
                if (is_all_digits(lhs) && is_all_digits(rhs) && lhs.size() <= 6 && rhs.size() <= 6) {
                    const int64_t a = std::stoll(lhs);
                    const int64_t b = std::stoll(rhs);
                    if (a >= 1 && a < b && b <= 10) {
                        static constexpr const char * kDenSg[11] = {
                            "", "", "half", "third", "quarter", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"
                        };
                        static constexpr const char * kDenPl[11] = {
                            "", "", "halves", "thirds", "quarters", "fifths", "sixths", "sevenths", "eighths", "ninths", "tenths"
                        };
                        return pfx + TextNormalizer::int_to_words(a) + " " + (a == 1 ? kDenSg[b] : kDenPl[b]) + sfx;
                    }
                    return pfx + TextNormalizer::int_to_words(a) + " out of " + TextNormalizer::int_to_words(b) + sfx;
                }
                // Word/word slash (and/or, clean/verbatim, Vulkan/CPU)
                if (to_lower_ascii(lhs) == "and" && to_lower_ascii(rhs) == "or") {
                    return pfx + "and or" + sfx;
                }
                if (lhs.size() >= 2 && rhs.size() >= 2 && !std::isdigit(static_cast<unsigned char>(lhs[0])) &&
                    !std::isdigit(static_cast<unsigned char>(rhs[0]))) {
                    return pfx + expand_token_en(lhs, YearMode::Never) + " or " + expand_token_en(rhs, YearMode::Never) + sfx;
                }
            }
        }
    }

    // 7c. Number ranges, year ranges & number-word hyphenated compounds
    //     (1800-1850, 1939-1945, 10-15, 2-8, 68-72, 20-minute, 4-bit, 24-layer)
    {
        const size_t dash = core.find('-', 1); // start at 1 so leading "-6" stays negative!
        if (dash != std::string::npos && dash + 1 < core.size() && core.find('-', dash + 1) == std::string::npos) {
            const std::string lhs = core.substr(0, dash);
            const std::string rhs = core.substr(dash + 1);
            int s0 = 0, s1 = 0;
            std::string n0, n1;
            size_t e0 = 0, e1 = 0;
            if (parse_signed_number(lhs, s0, n0, e0) && e0 == lhs.size()) {
                if (parse_signed_number(rhs, s1, n1, e1) && e1 == rhs.size()) {
                    if (year_mode != YearMode::Never && s0 == 0 && s1 == 0 &&
                        n0.size() == 4 && n1.size() == 4 &&
                        lhs.find(',') == std::string::npos && rhs.find(',') == std::string::npos &&
                        n0.find('.') == std::string::npos && n1.find('.') == std::string::npos) {
                        const int y0 = std::stoi(n0);
                        const int y1 = std::stoi(n1);
                        if (y0 >= 1100 && y0 <= 2099 && y1 >= 1100 && y1 <= 2099 && y0 < y1) {
                            return pfx + speak_year(y0) + " to " + speak_year(y1) + sfx;
                        }
                    }
                    return pfx + speak_parsed_number(s0, n0, YearMode::Never) + " to " +
                           speak_parsed_number(s1, n1, YearMode::Never) + sfx;
                }
                // Range with attached unit on rhs (e.g. "2-8kHz", "10-15ms")
                if (parse_signed_number(rhs, s1, n1, e1) && e1 < rhs.size()) {
                    if (const UnitInfo * ui = lookup_unit(rhs.substr(e1), true)) {
                        return pfx + speak_parsed_number(s0, n0, YearMode::Never) + " to " +
                               speak_parsed_number(s1, n1, YearMode::Never) + " " + ui->plural + sfx;
                    }
                }
                // Number-word compound (e.g. "20-minute", "4-bit", "24-layer", "120-clip")
                if (is_all_alpha(rhs)) {
                    return pfx + speak_parsed_number(s0, n0, YearMode::Never) + " " + expand_token_en(rhs, YearMode::Never) + sfx;
                }
            }
        }
    }

    // 7d. Decades & centuries: 1800s, 1840s, 1980s, 1990s, 2000s, 2020s, 1800's, '80s, '90s
    {
        std::string dec_num;
        if (core.size() == 5 && core[4] == 's' && is_all_digits(core.substr(0, 4)) && core[3] == '0') {
            dec_num = core.substr(0, 4);
        } else if (core.size() == 6 && core.compare(4, 2, "'s") == 0 && is_all_digits(core.substr(0, 4)) && core[3] == '0') {
            dec_num = core.substr(0, 4);
        }
        if (!dec_num.empty()) {
            const std::string sp = speak_decade(std::stoi(dec_num));
            if (!sp.empty()) return pfx + sp + sfx;
        }
        // Short apostrophe decade: '20s .. '90s (split_punct puts leading '\'' into pfx)
        if (!pfx.empty() && pfx.back() == '\'' && core.size() == 3 && core[2] == 's' &&
            std::isdigit(static_cast<unsigned char>(core[0])) && core[1] == '0') {
            const int d = (core[0] - '0') * 10;
            if (d >= 20 && d <= 90) {
                if (const char * p = decade_tens_plural(d)) {
                    return pfx.substr(0, pfx.size() - 1) + p + sfx;
                }
            }
        }
    }

    // 8. Ordinals: 1st, 2nd, 3rd, 21st, 42nd
    if (core.size() >= 3) {
        const std::string tail2 = to_lower_ascii(core.substr(core.size() - 2));
        const std::string head  = core.substr(0, core.size() - 2);
        if ((tail2 == "st" || tail2 == "nd" || tail2 == "rd" || tail2 == "th") && is_all_digits(head) && head.size() <= 9) {
            return pfx + TextNormalizer::ordinal_to_words(std::stoll(head)) + sfx;
        }
    }

    // 9. Number with optional sign (+/-/~/), commas, decimal point, and attached unit / scale / hardware suffix
    {
        int sign = 0;
        std::string clean_num;
        size_t num_end = 0;
        if (parse_signed_number(core, sign, clean_num, num_end)) {
            const std::string unit_raw = core.substr(num_end);
            if (unit_raw.empty()) {
                // Comma-formatted 4-digit numbers (e.g. "1,800", "1,024") are ALWAYS cardinal quantities, never years
                const YearMode eff_mode = (core.find(',') != std::string::npos) ? YearMode::Never : year_mode;
                return pfx + speak_parsed_number(sign, clean_num, eff_mode) + sfx;
            }
            if (const UnitInfo * ui = lookup_unit(unit_raw, true)) {
                const char * u_word = is_singular_number(sign, clean_num) ? ui->singular : ui->plural;
                return pfx + speak_parsed_number(sign, clean_num, YearMode::Never) + " " + u_word + sfx;
            }
            // Decimal scale abbreviations (e.g. 3.5B, 1.7B, 2.5M, 16k, 100k)
            if (sign == 0 && (unit_raw == "k" || unit_raw == "K")) {
                return pfx + speak_parsed_number(0, clean_num, YearMode::Never) + " thousand" + sfx;
            }
            if (sign == 0 && clean_num.find('.') != std::string::npos) {
                if (unit_raw == "B") return pfx + speak_parsed_number(0, clean_num, YearMode::Never) + " billion" + sfx;
                if (unit_raw == "M") return pfx + speak_parsed_number(0, clean_num, YearMode::Never) + " million" + sfx;
                if (unit_raw == "T") return pfx + speak_parsed_number(0, clean_num, YearMode::Never) + " trillion" + sfx;
            }
            // Hardware model identifiers: e.g. 780M, 890M, 7840HS, 2B, 4B (uppercase suffix 1-2 letters)
            if (sign == 0 && clean_num.find('.') == std::string::npos && unit_raw.size() <= 2 && is_all_upper_alpha(unit_raw)) {
                const int64_t val = (clean_num.size() <= 9) ? std::stoll(clean_num) : 0;
                std::string num_spoken;
                if (clean_num.size() == 4 && val >= 1000) {
                    num_spoken = digits_spelled(clean_num);
                } else {
                    num_spoken = speak_parsed_number(0, clean_num, YearMode::Never);
                }
                return pfx + num_spoken + " " + spell_letters(unit_raw) + sfx;
            }
        }
    }

    // 10. Clean snake_case identifiers from LLM output (e.g. "voice_unified" -> "voice unified")
    if (core.find('_') != std::string::npos && core.front() != '_' && core.back() != '_') {
        std::string out;
        size_t s = 0;
        while (s <= core.size()) {
            const size_t u = core.find('_', s);
            const std::string part = (u == std::string::npos) ? core.substr(s) : core.substr(s, u - s);
            if (!part.empty()) {
                if (!out.empty()) out += ' ';
                out += expand_token_en(part, YearMode::Never);
            }
            if (u == std::string::npos) break;
            s = u + 1;
        }
        if (!out.empty()) return pfx + out + sfx;
    }

    return raw;
}

// Compact multi-language integer-to-words for Romance languages (es, fr, it, pt)
std::string int_to_words_romance(int64_t n, const std::string & lang) {
    if (n < 0) {
        const char * neg = (lang == "fr") ? "moins " : "menos ";
        if (lang == "it") neg = "meno ";
        return std::string(neg) + int_to_words_romance(-n, lang);
    }
    if (lang == "es") {
        static constexpr const char * k0_19[20] = {
            "cero","uno","dos","tres","cuatro","cinco","seis","siete","ocho","nueve",
            "diez","once","doce","trece","catorce","quince","dieciseis","diecisiete","dieciocho","diecinueve"
        };
        static constexpr const char * kTensEs[10] = {
            "","","veinte","treinta","cuarenta","cincuenta","sesenta","setenta","ochenta","noventa"
        };
        static constexpr const char * kHundEs[10] = {
            "","ciento","doscientos","trescientos","cuatrocientos","quinientos","seiscientos","setecientos","ochocientos","novecientos"
        };
        if (n < 20) return k0_19[n];
        if (n < 30) return (n == 20) ? "veinte" : (std::string("veinti") + k0_19[n - 20]);
        if (n < 100) return std::string(kTensEs[n / 10]) + ((n % 10) ? (std::string(" y ") + k0_19[n % 10]) : "");
        if (n == 100) return "cien";
        if (n < 1000) return std::string(kHundEs[n / 100]) + ((n % 100) ? (" " + int_to_words_romance(n % 100, lang)) : "");
        if (n < 1000000) {
            const int64_t th = n / 1000, rem = n % 1000;
            std::string out = (th == 1) ? "mil" : (int_to_words_romance(th, lang) + " mil");
            if (rem) out += " " + int_to_words_romance(rem, lang);
            return out;
        }
    } else if (lang == "fr") {
        static constexpr const char * k0_19[20] = {
            "zero","un","deux","trois","quatre","cinq","six","sept","huit","neuf",
            "dix","onze","douze","treize","quatorze","quinze","seize","dix-sept","dix-huit","dix-neuf"
        };
        static constexpr const char * kTensFr[10] = {
            "","","vingt","trente","quarante","cinquante","soixante","soixante","quatre-vingt","quatre-vingt"
        };
        if (n < 20) return k0_19[n];
        if (n < 70) {
            int t = static_cast<int>(n / 10), u = static_cast<int>(n % 10);
            if (u == 0) return kTensFr[t];
            if (u == 1) return std::string(kTensFr[t]) + " et un";
            return std::string(kTensFr[t]) + "-" + k0_19[u];
        }
        if (n < 80) return (n == 71) ? "soixante et onze" : (std::string("soixante-") + k0_19[n - 60]);
        if (n == 80) return "quatre-vingts";
        if (n < 100) return std::string("quatre-vingt-") + k0_19[n - 80];
        if (n < 1000) {
            int h = static_cast<int>(n / 100), r = static_cast<int>(n % 100);
            std::string out = (h == 1) ? "cent" : (std::string(k0_19[h]) + " cent");
            if (r) out += " " + int_to_words_romance(r, lang);
            return out;
        }
        if (n < 1000000) {
            const int64_t th = n / 1000, rem = n % 1000;
            std::string out = (th == 1) ? "mille" : (int_to_words_romance(th, lang) + " mille");
            if (rem) out += " " + int_to_words_romance(rem, lang);
            return out;
        }
    } else if (lang == "it") {
        static constexpr const char * k0_19[20] = {
            "zero","uno","due","tre","quattro","cinque","sei","sette","otto","nove",
            "dieci","undici","dodici","tredici","quattordici","quindici","sedici","diciassette","diciotto","diciannove"
        };
        static constexpr const char * kTensIt[10] = {
            "","","venti","trenta","quaranta","cinquanta","sessanta","settanta","ottanta","novanta"
        };
        if (n < 20) return k0_19[n];
        if (n < 100) {
            std::string t = kTensIt[n / 10];
            int u = static_cast<int>(n % 10);
            if (u == 0) return t;
            if (u == 1 || u == 8) t.pop_back();
            return t + k0_19[u];
        }
        if (n < 1000) {
            int h = static_cast<int>(n / 100), r = static_cast<int>(n % 100);
            std::string out = (h == 1) ? "cento" : (std::string(k0_19[h]) + "cento");
            if (r) out += int_to_words_romance(r, lang);
            return out;
        }
        if (n < 1000000) {
            const int64_t th = n / 1000, rem = n % 1000;
            std::string out = (th == 1) ? "mille" : (int_to_words_romance(th, lang) + "mila");
            if (rem) out += " " + int_to_words_romance(rem, lang);
            return out;
        }
    } else if (lang == "pt" || lang == "pt-br") {
        static constexpr const char * k0_19[20] = {
            "zero","um","dois","tres","quatro","cinco","seis","sete","oito","nove",
            "dez","onze","doze","treze","catorze","quinze","dezesseis","dezessete","dezoito","dezenove"
        };
        static constexpr const char * kTensPt[10] = {
            "","","vinte","trinta","quarenta","cinquenta","sessenta","setenta","oitenta","noventa"
        };
        static constexpr const char * kHundPt[10] = {
            "","cento","duzentos","trezentos","quatrocentos","quinhentos","seiscentos","setecentos","oitocentos","novecentos"
        };
        if (n < 20) return k0_19[n];
        if (n < 100) return std::string(kTensPt[n / 10]) + ((n % 10) ? (std::string(" e ") + k0_19[n % 10]) : "");
        if (n == 100) return "cem";
        if (n < 1000) return std::string(kHundPt[n / 100]) + ((n % 100) ? (" e " + int_to_words_romance(n % 100, lang)) : "");
        if (n < 1000000) {
            const int64_t th = n / 1000, rem = n % 1000;
            std::string out = (th == 1) ? "mil" : (int_to_words_romance(th, lang) + " mil");
            if (rem) out += " " + int_to_words_romance(rem, lang);
            return out;
        }
    }
    return std::to_string(n);
}

std::string expand_token_romance(const std::string & raw, const std::string & lang) {
    const SplitToken st = split_punct(raw);
    const std::string & core = st.core;
    if (core.empty()) return raw;

    const char * pct = (lang == "fr") ? " pour cent"
                     : (lang == "it") ? " per cento"
                     : (lang == "pt" || lang == "pt-br") ? " por cento"
                     : " por ciento";
    const char * pt_word = (lang == "fr") ? " virgule "
                         : (lang == "it") ? " virgola "
                         : (lang == "pt" || lang == "pt-br") ? " virgula "
                         : " punto ";

    if (core.size() > 1 && core.back() == '%') {
        std::string inner = core.substr(0, core.size() - 1);
        int sign = 0; std::string num; size_t end = 0;
        if (parse_signed_number(inner, sign, num, end) && end == inner.size()) {
            const size_t dot = num.find('.');
            std::string sp = (dot == std::string::npos)
                ? int_to_words_romance(std::stoll(num) * (sign == -1 ? -1 : 1), lang)
                : (int_to_words_romance(std::stoll(num.substr(0, dot)), lang) + pt_word +
                   int_to_words_romance(std::stoll(num.substr(dot + 1)), lang));
            return st.pfx + sp + pct + st.sfx;
        }
    }
    if (core.compare(0, 7, "EUR_SYM") == 0 && is_all_digits(core.substr(7))) {
        return st.pfx + int_to_words_romance(std::stoll(core.substr(7)), lang) + " euros" + st.sfx;
    }
    if (core[0] == '$' && is_all_digits(core.substr(1))) {
        const char * dol = (lang == "fr") ? " dollars" : (lang == "it") ? " dollari" : " dolares";
        return st.pfx + int_to_words_romance(std::stoll(core.substr(1)), lang) + dol + st.sfx;
    }
    int sign = 0; std::string num; size_t end = 0;
    if (parse_signed_number(core, sign, num, end) && end == core.size()) {
        const size_t dot = num.find('.');
        if (dot == std::string::npos && num.size() <= 6) {
            return st.pfx + int_to_words_romance(std::stoll(num) * (sign == -1 ? -1 : 1), lang) + st.sfx;
        }
        if (dot != std::string::npos && dot <= 6) {
            const std::string fp = num.substr(dot + 1);
            if (fp.size() <= 3 && is_all_digits(fp)) {
                return st.pfx + int_to_words_romance(std::stoll(num.substr(0, dot)), lang) +
                       pt_word + int_to_words_romance(std::stoll(fp), lang) + st.sfx;
            }
        }
    }
    return raw;
}

bool is_non_year_context(const std::string & prev_low) {
    static const std::unordered_set<std::string> kNoYear = {
        "port", "id", "number", "no", "channel", "code", "pin", "zip", "model",
        "error", "line", "row", "column", "score", "count", "total", "size",
        "budget", "calories", "tokens", "words", "frames", "samples", "bytes",
        "step", "steps", "items", "users", "room", "suite", "apt", "apartment",
        "flight", "gate", "bus", "route", "highway", "exit", "page", "pages",
    };
    return kNoYear.count(prev_low) != 0;
}

bool is_quantity_noun_after_number(const std::string & next_low) {
    static const std::unordered_set<std::string> kQty = {
        "year", "years", "month", "months", "week", "weeks", "day", "days",
        "hour", "hours", "minute", "minutes", "second", "seconds", "ago",
        "dollar", "dollars", "euro", "euros", "pound", "pounds", "cent", "cents",
        "watt", "watts", "volt", "volts", "amp", "amps",
        "meter", "meters", "foot", "feet", "inch", "inches", "mile", "miles",
        "kilometer", "kilometers", "gram", "grams", "kilogram", "kilograms",
        "ton", "tons", "liter", "liters", "gallon", "gallons",
        "token", "tokens", "word", "words", "byte", "bytes", "frame", "frames",
        "sample", "samples", "pixel", "pixels", "clip", "clips", "item", "items",
        "people", "person", "species", "dinosaur", "dinosaurs", "animal", "animals",
        "bird", "birds", "car", "cars", "home", "homes", "house", "houses",
        "unit", "units", "time", "times", "percent", "degree", "degrees",
        "calorie", "calories", "point", "points", "step", "steps",
        "line", "lines", "page", "pages", "layer", "layers", "voice", "voices",
        "million", "billion", "trillion", "thousand", "hundred",
    };
    return kQty.count(next_low) != 0;
}

bool is_historical_year_cue_prev(const std::string & prev_low) {
    static const std::unordered_set<std::string> kCue = {
        "in", "from", "since", "until", "till", "by", "around", "circa", "c", "ca",
        "about", "before", "after", "during", "year", "early", "mid", "late",
        "born", "died", "founded", "established", "discovered", "coined", "named",
        "built", "created", "invented", "published", "written", "released",
        "started", "ended", "began", "lasted", "between", "through", "thru",
        "copyright", "of",
    };
    return kCue.count(prev_low) != 0;
}

bool is_historical_year_cue_next(const std::string & next_low) {
    static const std::unordered_set<std::string> kNext = {
        "bc", "bce", "ad", "ce", "b.c", "b.c.e", "a.d", "c.e",
        "was", "marked", "saw", "brought",
    };
    return kNext.count(next_low) != 0;
}

bool is_month_word_any(const std::string & low) {
    static const std::unordered_set<std::string> kM = {
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
        "january", "february", "march", "april", "june", "july", "august", "september",
        "october", "november", "december",
    };
    return kM.count(low) != 0;
}

bool is_bare_4digit_year(const std::string & core) {
    if (core.size() != 4 || !is_all_digits(core)) return false;
    const int v = std::stoi(core);
    return v >= 1100 && v <= 2099;
}

int parse_roman_1_to_20(const std::string & s) {
    static const std::unordered_map<std::string, int> kRoman = {
        {"I", 1}, {"II", 2}, {"III", 3}, {"IV", 4}, {"V", 5},
        {"VI", 6}, {"VII", 7}, {"VIII", 8}, {"IX", 9}, {"X", 10},
        {"XI", 11}, {"XII", 12}, {"XIII", 13}, {"XIV", 14}, {"XV", 15},
        {"XVI", 16}, {"XVII", 17}, {"XVIII", 18}, {"XIX", 19}, {"XX", 20},
    };
    auto it = kRoman.find(s);
    return (it != kRoman.end()) ? it->second : 0;
}

bool is_roman_cardinal_cue(const std::string & prev_low) {
    static const std::unordered_set<std::string> kCue = {
        "war", "part", "chapter", "volume", "vol", "section", "book", "act", "scene",
        "episode", "season", "phase", "stage", "level", "tier", "type", "class", "grade",
        "mark", "mk", "apollo", "saturn", "voyager", "gemini", "pioneer", "mariner",
        "article", "amendment", "appendix", "figure", "table", "plate", "opus",
        "symphony", "sonata", "concerto", "council", "vatican", "olympiad", "bowl",
        "rocky", "godfather", "shrek", "diablo", "civilization", "fantasy",
    };
    return kCue.count(prev_low) != 0;
}

bool is_roman_monarch_cue(const std::string & prev_low) {
    static const std::unordered_set<std::string> kMonarch = {
        "henry", "elizabeth", "edward", "george", "charles", "louis", "philip",
        "richard", "william", "james", "mary", "anne", "victoria", "peter",
        "catherine", "alexander", "nicholas", "frederick", "ferdinand", "alfonso",
        "gustav", "ivan", "john", "paul", "benedict", "francis", "pius", "leo",
        "gregory", "urban", "innocent", "clement", "king", "queen", "pope",
        "emperor", "empress", "tsar", "czar", "duke", "prince", "princess",
        "pharaoh", "ramses", "ptolemy", "cleopatra",
    };
    return kMonarch.count(prev_low) != 0;
}

} // namespace

std::string TextNormalizer::int_to_words(int64_t n) {
    if (n == 0) return "zero";
    std::string out;
    if (n < 0) {
        out = "minus ";
        n = -n;
    }
    struct Scale { int64_t val; const char * name; };
    constexpr Scale kScales[] = {
        {1000000000000LL, "trillion"},
        {1000000000LL,    "billion"},
        {1000000LL,       "million"},
        {1000LL,          "thousand"},
    };
    bool first = true;
    for (const auto & sc : kScales) {
        if (n >= sc.val) {
            if (!first) out += ' ';
            out += under_1000(static_cast<int>(n / sc.val));
            out += ' ';
            out += sc.name;
            n %= sc.val;
            first = false;
        }
    }
    if (n > 0) {
        if (!first) out += ' ';
        out += under_1000(static_cast<int>(n));
    }
    return out;
}

std::string TextNormalizer::ordinal_to_words(int64_t n) {
    std::string w = int_to_words(n);
    const size_t sp = w.rfind(' ');
    const std::string head = (sp == std::string::npos) ? "" : w.substr(0, sp + 1);
    const std::string last = (sp == std::string::npos) ? w : w.substr(sp + 1);

    static const std::unordered_map<std::string, std::string> kIrr = {
        {"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"},
        {"eight", "eighth"}, {"nine", "ninth"}, {"twelve", "twelfth"},
    };
    auto it = kIrr.find(last);
    if (it != kIrr.end()) return head + it->second;
    if (!last.empty() && last.back() == 'y') return head + last.substr(0, last.size() - 1) + "ieth";
    return head + last + "th";
}

std::string TextNormalizer::normalize(const std::string & text, const std::string & language) {
    std::string pre = clean_prose_and_unicode(text);

    std::istringstream iss(pre);
    std::vector<std::string> toks;
    std::string tok;
    while (iss >> tok) toks.push_back(tok);

    std::string out;
    const std::string llow = to_lower_ascii(language);
    const bool is_en = (llow.empty() || llow == "en" || llow == "en-us" || llow == "en-gb");
    const bool is_rom = (llow == "es" || llow == "fr" || llow == "it" || llow == "pt" || llow == "pt-br");

    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) out += ' ';
        if (!is_en) {
            out += is_rom ? expand_token_romance(toks[i], llow) : toks[i];
            continue;
        }

        const SplitToken st0 = split_punct(toks[i]);

        // Context-aware "St.": "123 Main St." -> "Street", "St. Louis" -> "Saint"
        if (st0.had_dot && to_lower_ascii(st0.core) == "st") {
            const bool next_is_cap = (i + 1 < toks.size() && !toks[i + 1].empty() &&
                                      std::isupper(static_cast<unsigned char>(toks[i + 1][0])));
            const bool prev_is_name = (i > 0 && !toks[i - 1].empty() &&
                                       (std::isupper(static_cast<unsigned char>(toks[i - 1][0])) ||
                                        std::isdigit(static_cast<unsigned char>(toks[i - 1][0]))));
            if (prev_is_name && (!next_is_cap || !st0.trail_after_dot.empty() || i + 1 == toks.size())) {
                const std::string end_dot = (i + 1 == toks.size() && st0.trail_after_dot.empty()) ? "." : "";
                out += st0.pfx + "Street" + end_dot + st0.trail_after_dot;
                continue;
            }
        }

        // Token-pair passes
        if (i + 1 < toks.size()) {
            const SplitToken st1 = split_punct(toks[i + 1]);
            const std::string low1 = to_lower_ascii(st1.core);

            // A0) Circa abbreviation before year: "c. 1800" / "ca. 1842" -> "circa ..."
            if (st0.had_dot && st0.trail_after_dot.empty() &&
                (to_lower_ascii(st0.core) == "c" || to_lower_ascii(st0.core) == "ca") &&
                !st1.core.empty() && std::isdigit(static_cast<unsigned char>(st1.core[0]))) {
                out += st0.pfx + "circa";
                continue;
            }

            // A1) Scientific binomial initial: "T. rex", "E. coli", "H. sapiens", "C. elegans"
            if (st0.had_dot && st0.trail_after_dot.empty() && st0.core.size() == 1 &&
                std::isupper(static_cast<unsigned char>(st0.core[0]))) {
                static const std::unordered_set<std::string> kSpecies = {
                    "rex", "rex's", "coli", "sapiens", "elegans", "erectus", "neanderthalensis",
                };
                if (kSpecies.count(low1)) {
                    out += st0.pfx + st0.core;
                    continue;
                }
            }

            // A) Time + AM/PM pair: "7:00 PM" -> "seven P M", "7 PM" -> "seven P M", "7:30 a.m." -> "seven thirty A M"
            if (st0.sfx.empty() && st1.pfx.empty() &&
                (low1 == "am" || low1 == "pm" || low1 == "a.m" || low1 == "p.m")) {
                const bool is_am = (low1[0] == 'a');
                const char * ap = is_am ? " A M" : " P M";
                const size_t colon = st0.core.find(':');
                if (colon != std::string::npos && colon > 0 && colon + 2 < st0.core.size()) {
                    const std::string hh = st0.core.substr(0, colon);
                    const std::string mm = st0.core.substr(colon + 1);
                    if (is_all_digits(hh) && is_all_digits(mm) && hh.size() <= 2 && mm.size() == 2) {
                        const int h = std::stoi(hh), m = std::stoi(mm);
                        if (h >= 0 && h <= 24 && m >= 0 && m <= 59) {
                            std::string res = int_to_words(h);
                            if (m > 0 && m < 10) res += " oh " + int_to_words(m);
                            else if (m >= 10)    res += " " + int_to_words(m);
                            out += st0.pfx + res + ap + st1.trail_after_dot;
                            ++i;
                            continue;
                        }
                    }
                } else if (is_all_digits(st0.core) && st0.core.size() <= 2) {
                    const int h = std::stoi(st0.core);
                    if (h >= 1 && h <= 12) {
                        out += st0.pfx + int_to_words(h) + ap + st1.trail_after_dot;
                        ++i;
                        continue;
                    }
                }
            }

            // B) Month + Day date pair: "Dec 8" / "Dec. 8," / "January 21" -> "December eighth"
            if (st1.pfx.empty() && is_all_digits(st1.core) && st1.core.size() <= 2) {
                const int day = std::stoi(st1.core);
                if (day >= 1 && day <= 31) {
                    if (const char * mn = lookup_month_abbr(to_lower_ascii(st0.core), st0.had_dot, true)) {
                        if (st0.trail_after_dot.empty()) {
                            out += st0.pfx + std::string(mn) + " " + ordinal_to_words(day) + st1.sfx;
                            ++i;
                            continue;
                        }
                    }
                }
            }

            // B2) Mixed fractions: "1 1/2" -> "one and a half", "2 3/4" -> "two and three quarters"
            if (st0.sfx.empty() && st1.pfx.empty() && is_all_digits(st0.core) && st0.core.size() <= 3) {
                const size_t sl = st1.core.find('/');
                if (sl != std::string::npos && sl > 0 && sl + 1 < st1.core.size() &&
                    st1.core.find('/', sl + 1) == std::string::npos) {
                    const std::string fa = st1.core.substr(0, sl);
                    const std::string fb = st1.core.substr(sl + 1);
                    if (is_all_digits(fa) && is_all_digits(fb) && fa.size() <= 2 && fb.size() <= 2) {
                        const int a = std::stoi(fa);
                        const int b = std::stoi(fb);
                        if (a >= 1 && a < b && b <= 10) {
                            static constexpr const char * kDenSg[11] = {
                                "", "", "half", "third", "quarter", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"
                            };
                            static constexpr const char * kDenPl[11] = {
                                "", "", "halves", "thirds", "quarters", "fifths", "sixths", "sevenths", "eighths", "ninths", "tenths"
                            };
                            std::string frac_sp;
                            if (a == 1 && (b == 2 || b == 4)) frac_sp = std::string("a ") + kDenSg[b];
                            else frac_sp = int_to_words(a) + " " + (a == 1 ? kDenSg[b] : kDenPl[b]);
                            out += st0.pfx + int_to_words(std::stoll(st0.core)) + " and " + frac_sp + st1.sfx;
                            ++i;
                            continue;
                        }
                    }
                }
            }

            // C) Numeric token or numeric range followed by standalone unit ("24 kHz", "2-8 kHz", "+3.0 dB", "35 W", "241.3 g")
            if (st0.sfx.empty() && st1.pfx.empty()) {
                if (const UnitInfo * ui = lookup_unit(st1.core, st1.core == "s" || st1.core == "g")) {
                    int sign = 0;
                    std::string clean_num;
                    size_t num_end = 0;
                    if (parse_signed_number(st0.core, sign, clean_num, num_end) && num_end == st0.core.size()) {
                        const char * u_word = is_singular_number(sign, clean_num) ? ui->singular : ui->plural;
                        out += st0.pfx + speak_parsed_number(sign, clean_num, YearMode::Never) + " " + u_word + st1.sfx;
                        ++i;
                        continue;
                    }
                    // Numeric range + unit: "2-8 kHz" -> "two to eight kilohertz"
                    const size_t dash = st0.core.find('-', 1);
                    if (dash != std::string::npos && dash + 1 < st0.core.size() &&
                        st0.core.find('-', dash + 1) == std::string::npos) {
                        int s0 = 0, s1 = 0; std::string n0, n1; size_t e0 = 0, e1 = 0;
                        const std::string lhs = st0.core.substr(0, dash);
                        const std::string rhs = st0.core.substr(dash + 1);
                        if (parse_signed_number(lhs, s0, n0, e0) && e0 == lhs.size() &&
                            parse_signed_number(rhs, s1, n1, e1) && e1 == rhs.size()) {
                            out += st0.pfx + speak_parsed_number(s0, n0, YearMode::Never) + " to " +
                                   speak_parsed_number(s1, n1, YearMode::Never) + " " + ui->plural + st1.sfx;
                            ++i;
                            continue;
                        }
                    }
                }
            }
        }

        // Context-aware short decade without apostrophe: "in the 80s", "late 90s", "early 60s"
        if (st0.core.size() == 3 && st0.core[2] == 's' &&
            std::isdigit(static_cast<unsigned char>(st0.core[0])) && st0.core[1] == '0' && i > 0) {
            const int d = (st0.core[0] - '0') * 10;
            if (d >= 20 && d <= 90) {
                const SplitToken prev_st = split_punct(toks[i - 1]);
                const std::string pl = to_lower_ascii(prev_st.core);
                if (prev_st.sfx.empty() && (pl == "the" || pl == "early" || pl == "mid" || pl == "late")) {
                    if (const char * p = decade_tens_plural(d)) {
                        out += st0.pfx + p + st0.sfx;
                        continue;
                    }
                }
            }
        }

        // Context-aware Roman numerals (I..XX):
        //   - Monarchs/Popes: "Henry VIII" -> "Henry the eighth", "Elizabeth II" -> "Elizabeth the second"
        //   - Wars/Parts/Chapters/Missions: "World War II" -> "World War two", "Chapter IV" -> "Chapter four"
        if (i > 0) {
            const int rval = parse_roman_1_to_20(st0.core);
            if (rval > 0) {
                const SplitToken prev_st = split_punct(toks[i - 1]);
                const std::string pl = to_lower_ascii(prev_st.core);
                if (prev_st.sfx.empty()) {
                    if (is_roman_monarch_cue(pl)) {
                        out += st0.pfx + "the " + ordinal_to_words(rval) + st0.sfx;
                        continue;
                    }
                    if (is_roman_cardinal_cue(pl)) {
                        out += st0.pfx + int_to_words(rval) + st0.sfx;
                        continue;
                    }
                }
            }
        }

        // Context-aware 4-digit year detection (modern 1900..2099 + historical 1000..1899)
        YearMode year_mode = YearMode::ModernOnly;
        std::string prev_low, next_low;
        SplitToken prev_st{}, next_st{};
        if (i > 0) {
            prev_st  = split_punct(toks[i - 1]);
            prev_low = to_lower_ascii(prev_st.core);
        }
        if (i + 1 < toks.size()) {
            next_st  = split_punct(toks[i + 1]);
            next_low = to_lower_ascii(next_st.core);
        }

        if (is_non_year_context(prev_low) || is_quantity_noun_after_number(next_low)) {
            year_mode = YearMode::Never;
        } else {
            bool hist_cue = false;
            if (is_historical_year_cue_prev(prev_low) || is_month_word_any(prev_low)) {
                hist_cue = true;
            }
            if (!hist_cue && is_historical_year_cue_next(next_low)) {
                hist_cue = true;
            }
            // "July 4, 1776", "July 4th, 1776", "in 1800, 1824, and 1842", "in the year 1800", "from 1800 to 1850"
            if (!hist_cue && is_bare_4digit_year(prev_st.core)) {
                hist_cue = true;
            }
            if (!hist_cue && i >= 2) {
                const SplitToken prev2_st = split_punct(toks[i - 2]);
                const std::string p2_low = to_lower_ascii(prev2_st.core);
                auto is_day_tok = [](const std::string & s) -> bool {
                    if (is_all_digits(s) && s.size() <= 2) return true;
                    if (s.size() >= 3 && s.size() <= 4) {
                        const std::string h = s.substr(0, s.size() - 2);
                        const std::string t = to_lower_ascii(s.substr(s.size() - 2));
                        if (is_all_digits(h) && (t == "st" || t == "nd" || t == "rd" || t == "th")) return true;
                    }
                    return false;
                };
                if (is_month_word_any(p2_low) && is_day_tok(prev_st.core)) {
                    hist_cue = true;
                } else if ((prev_low == "the" || prev_low == "early" || prev_low == "mid" || prev_low == "late" ||
                            prev_low == "about" || prev_low == "around" || prev_low == "circa") &&
                           is_historical_year_cue_prev(p2_low)) {
                    hist_cue = true;
                } else if ((prev_low == "to" || prev_low == "and" || prev_low == "or") &&
                           is_bare_4digit_year(prev2_st.core)) {
                    hist_cue = true;
                }
            }
            if (hist_cue) {
                year_mode = YearMode::AnyHistorical;
            }
        }
        out += expand_token_en(toks[i], year_mode, i + 1 == toks.size());
    }
    return out;
}

} // namespace llama_voice
