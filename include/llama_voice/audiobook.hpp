#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

struct AudiobookChapter {
    int                      index = 1;
    std::string              title;
    std::vector<std::string> paragraphs;
};

struct AudiobookChapterTiming {
    int         index      = 1;
    std::string title;
    double      start_s    = 0.0;
    double      end_s      = 0.0;
    double      duration_s = 0.0;
    size_t      char_count = 0;
};

inline std::string trim_audiobook_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline bool is_audiobook_heading_line(const std::string & trimmed, std::string & out_title) {
    if (trimmed.empty()) return false;
    // Markdown headings: "# Title", "## Chapter 1: Arrival", "### Prologue"
    if (trimmed[0] == '#') {
        size_t p = 0;
        while (p < trimmed.size() && trimmed[p] == '#') ++p;
        if (p <= 4 && p < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[p]))) {
            out_title = trim_audiobook_ws(trimmed.substr(p));
            // Strip trailing markdown hashes if present
            while (!out_title.empty() && out_title.back() == '#') out_title.pop_back();
            out_title = trim_audiobook_ws(out_title);
            return !out_title.empty();
        }
    }
    // Plain-text chapter headings: "Chapter 1", "CHAPTER II: ...", "Part 1 ...", "Prologue", "Epilogue"
    std::string lo;
    lo.reserve(trimmed.size());
    for (unsigned char c : trimmed) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo == "prologue" || lo == "epilogue" || lo == "introduction" || lo == "preface") {
        out_title = trimmed;
        return true;
    }
    if ((lo.rfind("chapter ", 0) == 0 || lo.rfind("part ", 0) == 0) && trimmed.size() <= 96) {
        // Avoid treating narrative prose like "Chapter one of his life ended." as a heading if it ends with a period.
        if (trimmed.back() != '.') {
            out_title = trimmed;
            return true;
        }
    }
    return false;
}

// Parse a .txt or .md manuscript into ordered chapters and blank-line paragraphs.
inline std::vector<AudiobookChapter> parse_audiobook_chapters(const std::string & raw_text) {
    std::vector<AudiobookChapter> chapters;
    AudiobookChapter cur;
    cur.index = 1;
    cur.title = "Chapter 1";
    bool has_explicit_chapter = false;
    std::string cur_para;

    auto flush_para = [&]() {
        const std::string t = trim_audiobook_ws(cur_para);
        if (!t.empty()) {
            cur.paragraphs.push_back(t);
        }
        cur_para.clear();
    };
    auto flush_chapter = [&]() {
        flush_para();
        if (!cur.paragraphs.empty()) {
            cur.index = static_cast<int>(chapters.size()) + 1;
            chapters.push_back(std::move(cur));
            cur = AudiobookChapter{};
        }
    };

    std::istringstream iss(raw_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string t = trim_audiobook_ws(line);
        if (t.empty()) {
            flush_para();
            continue;
        }
        std::string heading;
        if (is_audiobook_heading_line(t, heading)) {
            if (!cur.paragraphs.empty()) {
                flush_chapter();
            } else if (has_explicit_chapter && !cur.title.empty()) {
                // Consecutive headings (e.g. book title + chapter 1): adopt chapter heading
            }
            cur.title = heading;
            has_explicit_chapter = true;
            continue;
        }
        if (!cur_para.empty()) cur_para.push_back(' ');
        cur_para += t;
    }
    flush_chapter();
    return chapters;
}

inline std::string escape_audiobook_json(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string format_audiobook_chapters_json(
    const std::vector<AudiobookChapterTiming> & timings,
    double                                      total_s,
    uint32_t                                    sample_rate,
    const std::string &                         audio_file)
{
    std::ostringstream js;
    js.setf(std::ios::fixed);
    js.precision(3);
    js << "{\n"
       << "  \"audio_file\": \"" << escape_audiobook_json(audio_file) << "\",\n"
       << "  \"sample_rate\": " << sample_rate << ",\n"
       << "  \"total_duration_s\": " << total_s << ",\n"
       << "  \"chapter_count\": " << timings.size() << ",\n"
       << "  \"chapters\": [\n";
    for (size_t i = 0; i < timings.size(); ++i) {
        const auto & c = timings[i];
        js << "    {\"index\": " << c.index
           << ", \"title\": \"" << escape_audiobook_json(c.title) << "\""
           << ", \"start_s\": " << c.start_s
           << ", \"end_s\": " << c.end_s
           << ", \"duration_s\": " << c.duration_s
           << ", \"chars\": " << c.char_count << "}"
           << (i + 1 < timings.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    return js.str();
}

} // namespace llama_voice
