#include "llama_voice/text_normalizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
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

std::string spell_letters(const std::string & s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0) out += ' ';
        out += s[i];
    }
    return out;
}

// Replace UTF-8 smart punctuation and math symbols with clean ASCII equivalents
std::string normalize_unicode_punct(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (size_t i = 0; i < text.size(); ) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        // UTF-8 3-byte sequences E2 80 xx (smart quotes, dashes, ellipsis) and E2 86 92 (→)
        if (b0 == 0xE2 && i + 2 < text.size()) {
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
            if (b1 == 0x80) {
                if (b2 == 0x98 || b2 == 0x99) { out += '\''; i += 3; continue; } // ‘ ’
                if (b2 == 0x9C || b2 == 0x9D) { out += '"';  i += 3; continue; } // “ ”
                if (b2 == 0x93 || b2 == 0x94) { out += ", "; i += 3; continue; } // – —
                if (b2 == 0xA6) { out += "..."; i += 3; continue; }              // …
            }
            if (b1 == 0x86 && b2 == 0x92) { // →
                out += " to ";
                i += 3;
                continue;
            }
        }
        // UTF-8 2-byte sequences: ° (C2 B0), ± (C2 B1), µ (C2 B5), × (C3 97)
        if (b0 == 0xC2 && i + 1 < text.size()) {
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            if (b1 == 0xB0) {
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
            if (b1 == 0xB1) {
                out += " plus or minus ";
                i += 2;
                continue;
            }
            if (b1 == 0xB5 && i + 2 < text.size() && (text[i + 2] == 's' || text[i + 2] == 'S')) {
                out += "us";
                i += 3;
                continue;
            }
        }
        if (b0 == 0xC3 && i + 1 < text.size() && static_cast<uint8_t>(text[i + 1]) == 0x97) {
            // × attached to a digit (e.g. 2.5× -> 2.5x) or standalone -> times
            if (!out.empty() && std::isdigit(static_cast<unsigned char>(out.back()))) {
                out += 'x';
            } else {
                out += " times ";
            }
            i += 2;
            continue;
        }
        // ASCII arrow ->
        if (b0 == '-' && i + 1 < text.size() && text[i + 1] == '>') {
            out += " to ";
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

struct UnitInfo {
    const char * singular;
    const char * plural;
};

const UnitInfo * lookup_unit(const std::string & raw_unit, bool allow_single_letter) {
    const std::string low = to_lower_ascii(raw_unit);
    // Case-sensitive checks for single-letter / short units so normal words ("a", "s", "w") are never mis-expanded
    if (raw_unit == "W") {
        static constexpr UnitInfo kW{"watt", "watts"};
        return &kW;
    }
    if (raw_unit == "s" && allow_single_letter) {
        static constexpr UnitInfo kS{"second", "seconds"};
        return &kS;
    }
    if (low == "x" && allow_single_letter) {
        static constexpr UnitInfo kX{"times", "times"};
        return &kX;
    }
    static const std::unordered_map<std::string, UnitInfo> kUnits = {
        {"ms",  {"millisecond", "milliseconds"}},
        {"us",  {"microsecond", "microseconds"}},
        {"hz",  {"hertz", "hertz"}},
        {"khz", {"kilohertz", "kilohertz"}},
        {"mhz", {"megahertz", "megahertz"}},
        {"ghz", {"gigahertz", "gigahertz"}},
        {"kb",  {"kilobyte", "kilobytes"}},
        {"mb",  {"megabyte", "megabytes"}},
        {"gb",  {"gigabyte", "gigabytes"}},
        {"tb",  {"terabyte", "terabytes"}},
        {"kib", {"kibibyte", "kibibytes"}},
        {"mib", {"mebibyte", "mebibytes"}},
        {"gib", {"gibibyte", "gibibytes"}},
        {"tib", {"tebibyte", "tebibytes"}},
        {"db",  {"decibel", "decibels"}},
        {"kw",  {"kilowatt", "kilowatts"}},
        {"mw",  {"milliwatt", "milliwatts"}},
        {"mm",  {"millimeter", "millimeters"}},
        {"cm",  {"centimeter", "centimeters"}},
        {"km",  {"kilometer", "kilometers"}},
        {"kg",  {"kilogram", "kilograms"}},
        {"mph",  {"mile per hour", "miles per hour"}},
        {"km/h", {"kilometer per hour", "kilometers per hour"}},
        {"m/s",  {"meter per second", "meters per second"}},
        {"kbps", {"kilobit per second", "kilobits per second"}},
        {"mbps", {"megabit per second", "megabits per second"}},
        {"gbps", {"gigabit per second", "gigabits per second"}},
        {"fps",  {"frame per second", "frames per second"}},
        {"t/s",  {"token per second", "tokens per second"}},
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

bool parse_plain_number(const std::string & core, bool & neg, std::string & clean_num, size_t & num_end) {
    size_t idx = 0;
    neg = false;
    if (!core.empty() && core[idx] == '-' && core.size() > 1 && std::isdigit(static_cast<unsigned char>(core[1]))) {
        neg = true;
        ++idx;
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

std::string speak_parsed_number(bool neg, const std::string & clean_num, bool allow_year) {
    std::string spoken = neg ? "minus " : "";
    const size_t dot = clean_num.find('.');
    if (dot == std::string::npos) {
        if (clean_num.size() <= 12) {
            const int64_t val = std::stoll(clean_num);
            if (allow_year && !neg && clean_num.size() == 4 && val >= 1900 && val <= 2099) {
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

bool is_singular_number(bool neg, const std::string & clean_num) {
    return !neg && clean_num == "1";
}

std::string expand_token_en(const std::string & raw) {
    if (raw.empty()) return raw;

    const SplitToken st = split_punct(raw);
    const std::string & pfx  = st.pfx;
    const std::string & core = st.core;
    const std::string & sfx  = st.sfx;

    if (core.empty()) return raw;

    // 1. Common English abbreviations (with dot)
    if (st.had_dot) {
        static const std::unordered_map<std::string, std::string> kAbbr = {
            {"mr", "Mister"}, {"mrs", "Missus"}, {"ms", "Miss"}, {"dr", "Doctor"},
            {"prof", "Professor"}, {"st", "Saint"}, {"jr", "Junior"}, {"sr", "Senior"},
            {"vs", "versus"}, {"etc", "et cetera"}, {"approx", "approximately"},
        };
        auto it = kAbbr.find(to_lower_ascii(core));
        if (it != kAbbr.end()) {
            return pfx + it->second + st.trail_after_dot;
        }
    }

    // 2. Symbols: & -> and
    if (core == "&") return pfx + "and" + sfx;

    // 3. Technical compounds & exact case-sensitive acronyms (C++20, AVX-512, GPU, API, etc.)
    if (core == "C++" || core == "c++") return pfx + "C plus plus" + sfx;
    if (core.size() > 3 && (core.rfind("C++", 0) == 0 || core.rfind("c++", 0) == 0) && is_all_digits(core.substr(3))) {
        return pfx + "C plus plus " + TextNormalizer::int_to_words(std::stoll(core.substr(3))) + sfx;
    }
    if (core == "AVX-512" || core == "AVX512") return pfx + "A V X five twelve" + sfx;
    if (core == "AVX2") return pfx + "A V X two" + sfx;
    if (core == "RDNA3") return pfx + "R D N A three" + sfx;
    if (core == "Q8_0") return pfx + "Q eight zero" + sfx;
    if (core == "Q5_0") return pfx + "Q five zero" + sfx;
    if (core == "Q4_K_M") return pfx + "Q four K M" + sfx;
    if (core == "FP16" || core == "F16") return pfx + "F sixteen" + sfx;
    if (core == "FP32" || core == "F32") return pfx + "F thirty two" + sfx;
    if (core == "x64") return pfx + "X sixty four" + sfx;
    if (core == "arm64" || core == "ARM64") return pfx + "arm sixty four" + sfx;

    {
        static const std::unordered_map<std::string, std::string> kTechAcronyms = {
            {"CPU", "C P U"}, {"CPUs", "C P Us"},
            {"GPU", "G P U"}, {"GPUs", "G P Us"},
            {"iGPU", "I G P U"}, {"iGPUs", "I G P Us"},
            {"VRAM", "V ram"},
            {"API", "A P I"}, {"APIs", "A P Is"},
            {"HTTP", "H T T P"}, {"HTTPS", "H T T P S"},
            {"TCP", "T C P"}, {"UDP", "U D P"},
            {"TTS", "T T S"}, {"STT", "S T T"}, {"ASR", "A S R"},
            {"WER", "W E R"}, {"RTF", "R T F"}, {"SNR", "S N R"},
            {"LLM", "L L M"}, {"LLMs", "L L Ms"},
            {"DSP", "D S P"}, {"VAD", "V A D"}, {"DAC", "D A C"},
            {"PCM", "P C M"}, {"PCM16", "P C M sixteen"},
            {"WAV", "wave"}, {"WAVs", "waves"},
            {"MP3", "M P three"}, {"MP3s", "M P threes"},
            {"FLAC", "flack"}, {"SRT", "S R T"}, {"VTT", "V T T"},
            {"JSON", "J son"}, {"WS", "web socket"},
            {"TTFA", "time to first audio"}, {"EOS", "end of speech"},
            {"GGUF", "G G U F"}, {"GGUFs", "G G U Fs"},
            {"ONNX", "onyx"}, {"ggml", "G G M L"},
            {"AMD", "A M D"}, {"PC", "P C"}, {"PCs", "P Cs"},
            {"AI", "A I"}, {"OS", "O S"}, {"KV", "K V"}, {"RVQ", "R V Q"},
            {"CLI", "C L I"}, {"UI", "U I"}, {"SDK", "S D K"},
            {"SSH", "S S H"}, {"USB", "U S B"}, {"HDMI", "H D M I"},
            {"LED", "L E D"}, {"LEDs", "L E Ds"},
            {"TV", "T V"}, {"TVs", "T Vs"}, {"AC", "A C"}, {"HVAC", "H vac"},
            {"RT", "real time"},
        };
        auto it = kTechAcronyms.find(core);
        if (it != kTechAcronyms.end()) {
            return pfx + it->second + sfx;
        }
    }

    // 4. Version strings: v0.1.0, v1.2.0
    if ((core[0] == 'v' || core[0] == 'V') && core.size() >= 4 && std::isdigit(static_cast<unsigned char>(core[1])) &&
        core.find('.') != std::string::npos) {
        std::string rest = core.substr(1);
        bool valid_ver = true;
        std::vector<std::string> parts;
        size_t start = 0;
        while (start <= rest.size()) {
            size_t dot = rest.find('.', start);
            std::string part = (dot == std::string::npos) ? rest.substr(start) : rest.substr(start, dot - start);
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
            return pfx + spoken + sfx;
        }
    }

    // 5. Currency: $12, $12.50, $1,200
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

    // 6. Time: H:MM or HH:MM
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

    // 7. Percentage: 24% or 3.5%
    if (core.size() > 1 && core.back() == '%') {
        std::string inner = core.substr(0, core.size() - 1);
        std::string spoken = expand_token_en(inner);
        return pfx + spoken + " percent" + sfx;
    }

    // 8. Ordinals: 1st, 2nd, 3rd, 21st, 42nd
    if (core.size() >= 3) {
        const std::string tail2 = to_lower_ascii(core.substr(core.size() - 2));
        const std::string head  = core.substr(0, core.size() - 2);
        if ((tail2 == "st" || tail2 == "nd" || tail2 == "rd" || tail2 == "th") && is_all_digits(head) && head.size() <= 9) {
            return pfx + TextNormalizer::ordinal_to_words(std::stoll(head)) + sfx;
        }
    }

    // 9. Number with optional sign, commas, decimal point, and attached unit / hardware suffix
    {
        bool neg = false;
        std::string clean_num;
        size_t num_end = 0;
        if (parse_plain_number(core, neg, clean_num, num_end)) {
            const std::string unit_raw = core.substr(num_end);
            if (unit_raw.empty()) {
                return pfx + speak_parsed_number(neg, clean_num, true) + sfx;
            }
            if (const UnitInfo * ui = lookup_unit(unit_raw, true)) {
                const char * u_word = is_singular_number(neg, clean_num) ? ui->singular : ui->plural;
                return pfx + speak_parsed_number(neg, clean_num, false) + " " + u_word + sfx;
            }
            // Hardware model identifiers: e.g. 780M, 890M, 7840HS, 2B, 4B (uppercase suffix 1-2 letters)
            if (!neg && clean_num.find('.') == std::string::npos && unit_raw.size() <= 2 && is_all_upper_alpha(unit_raw)) {
                const int64_t val = (clean_num.size() <= 9) ? std::stoll(clean_num) : 0;
                std::string num_spoken;
                if (clean_num.size() == 4 && val >= 1000) {
                    // 7840HS -> seven eight four zero H S
                    num_spoken = digits_spelled(clean_num);
                } else {
                    num_spoken = speak_parsed_number(false, clean_num, false);
                }
                return pfx + num_spoken + " " + spell_letters(unit_raw) + sfx;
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

    std::istringstream iss(pre);
    std::vector<std::string> toks;
    std::string tok;
    while (iss >> tok) toks.push_back(tok);

    std::string out;
    const bool is_en = (language.empty() || language == "en");
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) out += ' ';
        if (!is_en) {
            out += toks[i];
            continue;
        }

        // Token-pair pass: numeric token followed by standalone unit (e.g. "24 kHz", "150 ms", "117 MiB", "65 dB", "35 W")
        if (i + 1 < toks.size()) {
            const SplitToken st0 = split_punct(toks[i]);
            const SplitToken st1 = split_punct(toks[i + 1]);
            bool neg = false;
            std::string clean_num;
            size_t num_end = 0;
            if (st0.sfx.empty() && parse_plain_number(st0.core, neg, clean_num, num_end) &&
                num_end == st0.core.size() && st1.pfx.empty()) {
                if (const UnitInfo * ui = lookup_unit(st1.core, st1.core == "s")) {
                    const char * u_word = is_singular_number(neg, clean_num) ? ui->singular : ui->plural;
                    out += st0.pfx + speak_parsed_number(neg, clean_num, false) + " " + u_word + st1.sfx;
                    ++i;
                    continue;
                }
            }
        }

        out += expand_token_en(toks[i]);
    }
    return out;
}

} // namespace llama_voice
