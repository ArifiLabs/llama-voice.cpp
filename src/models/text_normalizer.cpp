#include "llama_voice/text_normalizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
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

// Replace UTF-8 smart punctuation with clean ASCII equivalents
std::string normalize_unicode_punct(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (size_t i = 0; i < text.size(); ) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        // UTF-8 3-byte sequences E2 80 xx (smart quotes, dashes, ellipsis)
        if (b0 == 0xE2 && i + 2 < text.size()) {
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
            if (b1 == 0x80) {
                if (b2 == 0x98 || b2 == 0x99) { out += '\''; i += 3; continue; } // ‘ ’
                if (b2 == 0x9C || b2 == 0x9D) { out += '"';  i += 3; continue; } // “ ”
                if (b2 == 0x93 || b2 == 0x94) { out += ", "; i += 3; continue; } // – —
                if (b2 == 0xA6) { out += "..."; i += 3; continue; }              // …
            }
        }
        // Degree symbol C2 B0 (°)
        if (b0 == 0xC2 && i + 1 < text.size() && static_cast<uint8_t>(text[i + 1]) == 0xB0) {
            if (i + 2 < text.size() && (text[i + 2] == 'F' || text[i + 2] == 'f')) {
                out += " degrees Fahrenheit";
                i += 3;
                continue;
            }
            if (i + 2 < text.size() && (text[i + 2] == 'C' || text[i + 2] == 'c')) {
                out += " degrees Celsius";
                i += 3;
                continue;
            }
            out += " degrees";
            i += 2;
            continue;
        }
        // Drop brackets without adding extra space (matching Reverb training transcripts)
        if (b0 == '(' || b0 == ')' || b0 == '[' || b0 == ']' || b0 == '{' || b0 == '}') {
            ++i;
            continue;
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::string speak_year(int year) {
    if (year >= 2000 && year <= 2009) {
        return "two thousand" + (year == 2000 ? std::string("") : " " + std::string(kOnes[year - 2000]));
    }
    if (year >= 2010 && year <= 2099) {
        return "twenty " + under_1000(year - 2000);
    }
    if (year >= 1900 && year <= 1999) {
        int lo = year % 100;
        if (lo == 0) return "nineteen hundred";
        if (lo < 10) return "nineteen oh " + std::string(kOnes[lo]);
        return "nineteen " + under_1000(lo);
    }
    return TextNormalizer::int_to_words(year);
}

std::string expand_token_en(const std::string & raw) {
    if (raw.empty()) return raw;

    // Separate leading/trailing punctuation
    size_t lead = 0;
    while (lead < raw.size() && (raw[lead] == '"' || raw[lead] == '\'')) ++lead;
    size_t trail = raw.size();
    while (trail > lead && (raw[trail - 1] == ',' || raw[trail - 1] == ';' || raw[trail - 1] == ':' ||
                            raw[trail - 1] == '!' || raw[trail - 1] == '?' || raw[trail - 1] == '"' ||
                            raw[trail - 1] == '\'')) {
        --trail;
    }
    // Keep trailing period attached temporarily for abbreviation checks (Dr., Mr., etc.)
    bool had_dot = false;
    size_t core_end = trail;
    if (core_end > lead && raw[core_end - 1] == '.') {
        // Check if it's an ellipsis "..."
        if (core_end >= lead + 3 && raw[core_end - 2] == '.' && raw[core_end - 3] == '.') {
            core_end -= 3;
        } else {
            had_dot = true;
            --core_end;
        }
    }

    const std::string pfx  = raw.substr(0, lead);
    const std::string core = raw.substr(lead, core_end - lead);
    const std::string sfx  = (had_dot ? "." : "") + raw.substr(trail);

    if (core.empty()) return raw;

    // 1. Common English abbreviations (with dot)
    if (had_dot) {
        static const std::unordered_map<std::string, std::string> kAbbr = {
            {"mr", "Mister"}, {"mrs", "Missus"}, {"ms", "Miss"}, {"dr", "Doctor"},
            {"prof", "Professor"}, {"st", "Saint"}, {"jr", "Junior"}, {"sr", "Senior"},
            {"vs", "versus"}, {"etc", "et cetera"}, {"approx", "approximately"},
        };
        auto it = kAbbr.find(to_lower_ascii(core));
        if (it != kAbbr.end()) {
            return pfx + it->second + raw.substr(trail);
        }
    }

    // 2. Symbols: & -> and
    if (core == "&") return pfx + "and" + sfx;

    // 3. Currency: $12, $12.50, $1,200
    if (core[0] == '$' && core.size() > 1) {
        std::string num;
        for (size_t i = 1; i < core.size(); ++i) {
            if (core[i] != ',') num.push_back(core[i]);
        }
        const size_t dot = num.find('.');
        if (dot == std::string::npos && is_all_digits(num)) {
            const int64_t dollars = std::stoll(num);
            return pfx + TextNormalizer::int_to_words(dollars) + (dollars == 1 ? " dollar" : " dollars") + sfx;
        }
        if (dot != std::string::npos) {
            const std::string d_str = num.substr(0, dot);
            const std::string c_str = num.substr(dot + 1);
            if (is_all_digits(d_str) && is_all_digits(c_str) && c_str.size() <= 2) {
                const int64_t dollars = std::stoll(d_str);
                int64_t cents = std::stoll(c_str);
                if (c_str.size() == 1) cents *= 10;
                std::string res = TextNormalizer::int_to_words(dollars) + (dollars == 1 ? " dollar" : " dollars");
                if (cents > 0) {
                    res += " and " + TextNormalizer::int_to_words(cents) + (cents == 1 ? " cent" : " cents");
                }
                return pfx + res + sfx;
            }
        }
    }

    // 4. Time: H:MM or HH:MM
    const size_t colon = core.find(':');
    if (colon != std::string::npos && colon > 0 && colon + 2 < core.size()) {
        const std::string hh = core.substr(0, colon);
        const std::string mm = core.substr(colon + 1);
        if (is_all_digits(hh) && is_all_digits(mm) && hh.size() <= 2 && mm.size() == 2) {
            const int h = std::stoi(hh);
            const int m = std::stoi(mm);
            if (h >= 0 && h <= 24 && m >= 0 && m <= 59) {
                std::string res = TextNormalizer::int_to_words(h);
                if (m == 0) res += " o'clock";
                else if (m < 10) res += " oh " + TextNormalizer::int_to_words(m);
                else res += " " + TextNormalizer::int_to_words(m);
                return pfx + res + sfx;
            }
        }
    }

    // 5. Percentage: 24% or 3.5%
    if (core.size() > 1 && core.back() == '%') {
        std::string inner = core.substr(0, core.size() - 1);
        std::string spoken = expand_token_en(inner);
        return pfx + spoken + " percent" + sfx;
    }

    // 6. Ordinals: 1st, 2nd, 3rd, 21st, 42nd
    if (core.size() >= 3) {
        const std::string tail2 = to_lower_ascii(core.substr(core.size() - 2));
        const std::string head  = core.substr(0, core.size() - 2);
        if ((tail2 == "st" || tail2 == "nd" || tail2 == "rd" || tail2 == "th") && is_all_digits(head) && head.size() <= 9) {
            return pfx + TextNormalizer::ordinal_to_words(std::stoll(head)) + sfx;
        }
    }

    // 7. Number with optional sign, commas, decimal point, and unit suffix (e.g., 1,234, -5, 3.14, 24kHz, 100ms, 2x)
    {
        size_t idx = 0;
        bool neg = false;
        if (core[idx] == '-' && core.size() > 1 && std::isdigit(static_cast<unsigned char>(core[1]))) {
            neg = true;
            ++idx;
        }
        std::string clean_num;
        bool seen_dot = false;
        size_t num_end = idx;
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
        if (!clean_num.empty()) {
            const std::string unit_raw = core.substr(num_end);
            const std::string unit_low = to_lower_ascii(unit_raw);
            std::string unit_spoken;
            bool unit_ok = unit_raw.empty();
            if (!unit_ok) {
                static const std::unordered_map<std::string, std::string> kUnits = {
                    {"ms", "milliseconds"}, {"s", "seconds"}, {"hz", "hertz"}, {"khz", "kilohertz"},
                    {"mhz", "megahertz"}, {"ghz", "gigahertz"}, {"mb", "megabytes"}, {"gb", "gigabytes"},
                    {"kb", "kilobytes"}, {"km", "kilometers"}, {"kg", "kilograms"}, {"x", "times"},
                };
                auto it = kUnits.find(unit_low);
                if (it != kUnits.end()) {
                    unit_spoken = " " + it->second;
                    unit_ok = true;
                }
            }
            if (unit_ok) {
                std::string spoken = neg ? "minus " : "";
                const size_t dot = clean_num.find('.');
                if (dot == std::string::npos) {
                    if (clean_num.size() <= 12) {
                        const int64_t val = std::stoll(clean_num);
                        if (!neg && unit_raw.empty() && clean_num.size() == 4 && val >= 1900 && val <= 2099) {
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
                return pfx + spoken + unit_spoken + sfx;
            }
        }
    }

    return raw;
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
    std::string pre = normalize_unicode_punct(text);

    // Collapse whitespace and expand English tokens
    std::istringstream iss(pre);
    std::string tok;
    std::string out;
    bool first = true;
    const bool is_en = (language.empty() || language == "en");
    while (iss >> tok) {
        if (!first) out += ' ';
        first = false;
        out += is_en ? expand_token_en(tok) : tok;
    }
    return out;
}

} // namespace llama_voice
