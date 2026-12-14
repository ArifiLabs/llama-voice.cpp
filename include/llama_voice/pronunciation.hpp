#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_voice {

struct PronunciationEntry {
    std::string ipa;    // Exact IPA override for phoneme-driven engines (Kokoro-82M, Kale-Nano)
    std::string say;    // Latin phonetic respelling for text-token engines (Reverb-TTS, Qwen3-TTS, fallback)
    std::string native; // Optional native-script form (e.g. Arabic/Japanese/Cyrillic) for multilingual script-aware engines (OmniVoice, Breeze-TTS-2)
};

struct InlinePronunciationResult {
    std::string                             text;       // Text with placeholders (phoneme mode) or respellings (text mode)
    std::unordered_map<std::string, std::string> ipa_slots; // lowercase placeholder -> exact IPA string
};

// Lightweight, zero-VRAM, live-reloadable custom pronunciation override registry.
// Supports both:
//   1. Inline overrides in any TTS text:
//        [Arifi](/ɑːɹˈiːfiː/)            -> exact IPA on Kokoro/Kale, "Arifi" on Reverb
//        [Arifi](/ɑːɹˈiːfiː/|Ah reef ee) -> exact IPA on Kokoro/Kale, "Ah reef ee" on Reverb
//        [ecobee](ee co bee)             -> "ee co bee" on all 3 engines
//   2. Live-reloaded --pronunciations-file (text "word = /ipa/ | respelling" or JSON object).
class PronunciationLexicon {
public:
    static PronunciationLexicon & global() {
        static PronunciationLexicon inst;
        return inst;
    }

    static std::string to_lower_ascii(const std::string & s) {
        std::string out = s;
        for (char & c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::string trim(const std::string & s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    bool has_entries() const noexcept {
        return has_entries_.load(std::memory_order_relaxed);
    }

    size_t size() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return entries_.size();
    }

    void clear() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        entries_.clear();
        has_entries_.store(false, std::memory_order_relaxed);
    }

    void set(const std::string & word, PronunciationEntry entry) {
        const std::string key = to_lower_ascii(trim(word));
        if (key.empty() || (entry.ipa.empty() && entry.say.empty() && entry.native.empty())) return;
        std::unique_lock<std::shared_mutex> lk(mu_);
        entries_[key] = std::move(entry);
        has_entries_.store(true, std::memory_order_relaxed);
    }

    bool remove(const std::string & word) {
        const std::string key = to_lower_ascii(trim(word));
        if (key.empty()) return false;
        std::unique_lock<std::shared_mutex> lk(mu_);
        const bool erased = entries_.erase(key) > 0;
        has_entries_.store(!entries_.empty(), std::memory_order_relaxed);
        return erased;
    }

    std::vector<std::pair<std::string, PronunciationEntry>> snapshot() const {
        std::vector<std::pair<std::string, PronunciationEntry>> out;
        {
            std::shared_lock<std::shared_mutex> lk(mu_);
            out.reserve(entries_.size());
            for (const auto & kv : entries_) out.push_back(kv);
        }
        std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        return out;
    }

    bool save_to_file(const std::string & path, std::string * err = nullptr) const {
        if (path.empty()) {
            if (err) *err = "No pronunciations file configured";
            return false;
        }
        const auto rows = snapshot();
        std::ofstream ofs(path, std::ios::trunc);
        if (!ofs) {
            if (err) *err = "Cannot write pronunciations file: " + path;
            return false;
        }
        ofs << "# llama-voice.cpp custom pronunciations (word = /ipa/ | respelling [| native_script])\n";
        for (const auto & [word, e] : rows) {
            ofs << word << " = ";
            if (!e.ipa.empty() && (!e.say.empty() || !e.native.empty())) {
                ofs << "/" << e.ipa << "/ | " << (e.say.empty() ? word : e.say);
                if (!e.native.empty()) ofs << " | " << e.native;
                ofs << "\n";
            } else if (!e.ipa.empty()) {
                ofs << "/" << e.ipa << "/\n";
            } else {
                ofs << (e.say.empty() ? word : e.say);
                if (!e.native.empty()) ofs << " | " << e.native;
                ofs << "\n";
            }
        }
        return static_cast<bool>(ofs);
    }

    bool lookup(const std::string & word, PronunciationEntry & out) const {
        if (!has_entries_.load(std::memory_order_relaxed) || word.empty()) return false;
        const std::string key = to_lower_ascii(word);
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        out = it->second;
        return true;
    }

    // Parse either line-based ("word = /ipa/ | respelling") or JSON object format.
    bool load_from_string(const std::string & content, std::string * err = nullptr) {
        std::unordered_map<std::string, PronunciationEntry> parsed;
        const std::string t = trim(content);
        if (t.empty()) {
            std::unique_lock<std::shared_mutex> lk(mu_);
            entries_.clear();
            has_entries_.store(false, std::memory_order_relaxed);
            return true;
        }
        if (t.front() == '{') {
            if (!parse_json_object(t, parsed, err)) return false;
        } else {
            parse_line_format(t, parsed);
        }
        std::unique_lock<std::shared_mutex> lk(mu_);
        entries_ = std::move(parsed);
        has_entries_.store(!entries_.empty(), std::memory_order_relaxed);
        return true;
    }

    bool load_from_file(const std::string & path, std::string * err = nullptr) {
        std::ifstream ifs(path);
        if (!ifs) {
            if (err) *err = "Cannot open pronunciations file: " + path;
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return load_from_string(ss.str(), err);
    }

    // Preprocess inline [word](/ipa/), [word](/ipa/|say), and [word](say) tags BEFORE normalization.
    // When `for_phoneme_engine` is true (Kokoro/Kale), exact /ipa/ tags become pure-letter placeholders
    // (e.g. "lvipaslotA") so TextNormalizer never mutates them; G2P resolves them directly to exact IPA.
    // When false (Reverb-TTS), uses `say` respelling if provided, otherwise keeps `word`.
    static InlinePronunciationResult preprocess_inline(const std::string & text, bool for_phoneme_engine) {
        InlinePronunciationResult res;
        if (text.find('[') == std::string::npos) {
            res.text = text;
            return res;
        }
        res.text.reserve(text.size() + 16);
        int slot_idx = 0;
        for (size_t i = 0; i < text.size(); ) {
            if (text[i] == '[') {
                const size_t cb = text.find(']', i + 1);
                if (cb != std::string::npos && cb + 1 < text.size() && text[cb + 1] == '(') {
                    const size_t cp = text.find(')', cb + 2);
                    if (cp != std::string::npos && cp - cb < 180) {
                        const std::string word = text.substr(i + 1, cb - i - 1);
                        const std::string spec = trim(text.substr(cb + 2, cp - cb - 2));
                        // Skip Markdown hyperlinks [label](https://...) or [label](file://...)
                        const std::string slow = to_lower_ascii(spec);
                        const bool is_link = (slow.rfind("http://", 0) == 0 || slow.rfind("https://", 0) == 0 ||
                                              slow.rfind("file://", 0) == 0 || slow.rfind("mailto:", 0) == 0 ||
                                              slow.find(".md") != std::string::npos || slow.find(".html") != std::string::npos);
                        if (!is_link && !word.empty() && !spec.empty()) {
                            std::string ipa_part;
                            std::string say_part;
                            if (spec.front() == '/') {
                                const size_t close_sl = spec.find('/', 1);
                                if (close_sl != std::string::npos) {
                                    ipa_part = trim(spec.substr(1, close_sl - 1));
                                    const size_t bar = spec.find('|', close_sl + 1);
                                    if (bar != std::string::npos) {
                                        say_part = trim(spec.substr(bar + 1));
                                    }
                                }
                            } else {
                                say_part = spec;
                            }
                            if (for_phoneme_engine && !ipa_part.empty()) {
                                // Encode slot index with letters only (a..z) so TextNormalizer leaves it intact!
                                std::string tag = "lvipaslot";
                                int v = slot_idx++;
                                do {
                                    tag.push_back(static_cast<char>('a' + (v % 26)));
                                    v /= 26;
                                } while (v > 0);
                                res.ipa_slots[tag] = ipa_part;
                                res.text += tag;
                                i = cp + 1;
                                continue;
                            }
                            if (!say_part.empty()) {
                                res.text += say_part;
                                i = cp + 1;
                                continue;
                            }
                            if (!ipa_part.empty()) {
                                // Text-token engine fallback when only /ipa/ was supplied: keep original word
                                res.text += word;
                                i = cp + 1;
                                continue;
                            }
                        }
                    }
                }
            }
            res.text.push_back(text[i++]);
        }
        return res;
    }

    // Apply whole-word phonetic respellings (`entry.say`, or `entry.native` when allow_native_script=true)
    // for text-token engines. Latin-only engines (Reverb-TTS, Qwen3-TTS) pass allow_native_script=false
    // so non-Latin native script overrides never break them; multilingual engines (OmniVoice, Breeze-TTS-2)
    // pass allow_native_script=true to unlock true native-script code-switching inside English prose.
    std::string apply_text_respellings(const std::string & text, bool allow_native_script = false) const {
        if (!has_entries_.load(std::memory_order_relaxed) || text.empty()) return text;
        std::shared_lock<std::shared_mutex> lk(mu_);
        if (entries_.empty()) return text;

        auto pick_form = [allow_native_script](const PronunciationEntry & e) -> const std::string & {
            if (allow_native_script && !e.native.empty()) return e.native;
            return e.say;
        };

        std::string out;
        out.reserve(text.size() + 32);
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (std::isalnum(c)) {
                size_t j = i;
                while (j < n && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '\'' || text[j] == '-')) {
                    ++j;
                }
                const std::string tok = text.substr(i, j - i);
                const std::string low = to_lower_ascii(tok);
                auto it = entries_.find(low);
                if (it != entries_.end() && !pick_form(it->second).empty()) {
                    out += pick_form(it->second);
                } else if (low.size() > 2 && low.compare(low.size() - 2, 2, "'s") == 0) {
                    auto pit = entries_.find(low.substr(0, low.size() - 2));
                    if (pit != entries_.end() && !pick_form(pit->second).empty()) {
                        out += pick_form(pit->second);
                        out += tok.substr(tok.size() - 2);
                    } else {
                        out += tok;
                    }
                } else {
                    out += tok;
                }
                i = j;
            } else {
                out.push_back(text[i++]);
            }
        }
        return out;
    }

private:
    static void parse_line_format(const std::string & content, std::unordered_map<std::string, PronunciationEntry> & out) {
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            line = trim(line);
            if (line.empty()) continue;
            size_t sep = line.find('=');
            if (sep == std::string::npos) sep = line.find('\t');
            if (sep == std::string::npos || sep == 0 || sep + 1 >= line.size()) continue;
            const std::string key = to_lower_ascii(trim(line.substr(0, sep)));
            const std::string val = trim(line.substr(sep + 1));
            if (key.empty() || val.empty()) continue;

            PronunciationEntry e;
            if (val.front() == '/') {
                const size_t close_sl = val.find('/', 1);
                if (close_sl != std::string::npos) {
                    e.ipa = trim(val.substr(1, close_sl - 1));
                    const size_t bar = val.find('|', close_sl + 1);
                    if (bar != std::string::npos) {
                        const std::string rest = trim(val.substr(bar + 1));
                        const size_t bar2 = rest.find('|');
                        if (bar2 != std::string::npos) {
                            e.say    = trim(rest.substr(0, bar2));
                            e.native = trim(rest.substr(bar2 + 1));
                        } else {
                            e.say = rest;
                        }
                    }
                }
            } else {
                const size_t bar = val.find('|');
                if (bar != std::string::npos) {
                    const std::string p1 = trim(val.substr(0, bar));
                    const std::string p2 = trim(val.substr(bar + 1));
                    if (!p1.empty() && p1.front() == '/' && p1.back() == '/' && p1.size() >= 3) {
                        e.ipa = trim(p1.substr(1, p1.size() - 2));
                        const size_t bar2 = p2.find('|');
                        if (bar2 != std::string::npos) {
                            e.say    = trim(p2.substr(0, bar2));
                            e.native = trim(p2.substr(bar2 + 1));
                        } else {
                            e.say = p2;
                        }
                    } else if (!p2.empty() && p2.front() == '/' && p2.back() == '/' && p2.size() >= 3) {
                        e.say = p1;
                        e.ipa = trim(p2.substr(1, p2.size() - 2));
                    } else {
                        e.say    = p1;
                        e.native = p2;
                    }
                } else {
                    e.say = val;
                }
            }
            if (!e.ipa.empty() || !e.say.empty() || !e.native.empty()) out[key] = std::move(e);
        }
    }

    static bool read_json_string(const std::string & s, size_t & pos, std::string & out) {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < s.size()) {
                const char esc = s[pos++];
                if (esc == '"' || esc == '\\' || esc == '/') out.push_back(esc);
                else if (esc == 'n') out.push_back('\n');
                else if (esc == 't') out.push_back('\t');
                else out.push_back(esc);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_json_object(
        const std::string & s,
        std::unordered_map<std::string, PronunciationEntry> & out,
        std::string * err) {
        size_t pos = 0;
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos >= s.size() || s[pos] != '{') {
            if (err) *err = "Expected JSON object";
            return false;
        }
        ++pos;
        while (pos < s.size()) {
            while (pos < s.size() && (std::isspace(static_cast<unsigned char>(s[pos])) || s[pos] == ',')) ++pos;
            if (pos < s.size() && s[pos] == '}') return true;
            std::string key;
            if (!read_json_string(s, pos, key)) {
                if (err) *err = "Invalid JSON key in pronunciations file";
                return false;
            }
            while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
            if (pos >= s.size() || s[pos] != ':') {
                if (err) *err = "Expected ':' after JSON key";
                return false;
            }
            ++pos;
            while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
            PronunciationEntry e;
            if (pos < s.size() && s[pos] == '"') {
                std::string val;
                if (!read_json_string(s, pos, val)) return false;
                val = trim(val);
                if (val.size() >= 3 && val.front() == '/' && val.back() == '/') {
                    e.ipa = trim(val.substr(1, val.size() - 2));
                } else {
                    e.say = val;
                }
            } else if (pos < s.size() && s[pos] == '{') {
                ++pos;
                while (pos < s.size()) {
                    while (pos < s.size() && (std::isspace(static_cast<unsigned char>(s[pos])) || s[pos] == ',')) ++pos;
                    if (pos < s.size() && s[pos] == '}') { ++pos; break; }
                    std::string fk, fv;
                    if (!read_json_string(s, pos, fk)) return false;
                    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
                    if (pos >= s.size() || s[pos] != ':') return false;
                    ++pos;
                    if (!read_json_string(s, pos, fv)) return false;
                    const std::string fl = to_lower_ascii(fk);
                    if (fl == "ipa" || fl == "phonemes") e.ipa = trim(fv);
                    else if (fl == "say" || fl == "respell" || fl == "text") e.say = trim(fv);
                    else if (fl == "native" || fl == "script") e.native = trim(fv);
                }
            } else {
                if (err) *err = "Unexpected JSON value in pronunciations file";
                return false;
            }
            const std::string klow = to_lower_ascii(trim(key));
            if (!klow.empty() && (!e.ipa.empty() || !e.say.empty() || !e.native.empty())) {
                out[klow] = std::move(e);
            }
        }
        return true;
    }

    mutable std::shared_mutex                           mu_;
    std::unordered_map<std::string, PronunciationEntry> entries_;
    std::atomic<bool>                                   has_entries_{false};
};

} // namespace llama_voice
