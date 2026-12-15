#pragma once

#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/studio_fx.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace llama_voice {

struct VoiceSegment {
    enum class Kind { Text, Cue, Pause } kind = Kind::Text;
    std::string text;           // spoken text (Text) or normalized cue name (Cue)
    std::string mood;           // active mood for Text (empty = base voice default)
    std::string expressiveness; // optional expressiveness tier: "steady", "balanced", "expressive", or ""
    std::string language;       // optional target language override (ISO-2/ISO-3, e.g. "fr","arb","ro", or "")
    std::string instruct;       // optional OmniVoice style instruction (empty = "None")
    int         pause_ms = 0;
};

struct VoiceDirectiveParseResult {
    std::vector<VoiceSegment> segments;
    std::string               final_mood;
    std::string               final_expressiveness;
    std::string               final_language;
    std::string               final_instruct;
    bool                      had_directives = false;
};

struct SplitVoiceName {
    std::string root_base;      // e.g. "joker" from "joker__manic_studio" or "joker_studio"
    std::string explicit_mood;  // e.g. "manic" from "joker__manic_studio", else ""
    std::string preset_suffix;  // e.g. "_studio", "_fast", "_brisk", "_mild", or ""
};

// Zero-dependency inline directive parser for multi-mood voice switching,
// nonverbal audio cue splicing ([chuckle], [laugh], [hmm]), and pauses ([pause:300]).
// Never interferes with PronunciationLexicon inline syntax [word](/ipa/) or [word](respelling)
// because directives are strictly standalone brackets NOT followed by '('.
class VoiceDirectives {
public:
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

    static bool is_valid_token(const std::string & tok) {
        if (tok.empty() || tok.size() > 24) return false;
        for (char c : tok) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (!std::isalnum(u) && c != '_' && c != '-') return false;
        }
        return true;
    }

    static std::string canonical_cue_name(const std::string & raw) {
        const std::string t = to_lower_ascii(trim(raw));
        if (t == "laughs" || t == "laughing") return "laugh";
        if (t == "chuckles" || t == "chuckling") return "chuckle";
        if (t == "sighs" || t == "sighing") return "sigh";
        if (t == "scoffs" || t == "scoffing") return "scoff";
        if (t == "gasps" || t == "gasping") return "gasp";
        if (t == "snickers" || t == "snickering") return "snicker";
        if (t == "giggles" || t == "giggling") return "giggle";
        if (t == "cackles" || t == "cackling") return "cackle";
        if (t == "coughs" || t == "coughing") return "cough";
        if (t == "groans" || t == "groaning") return "groan";
        if (t == "snorts" || t == "snorting") return "snort";
        if (t == "hm" || t == "hmmm") return "hmm";
        return t;
    }

    static bool is_known_shorthand_cue(const std::string & canon) {
        static const char * const kCues[] = {
            "chuckle", "laugh", "giggle", "cackle", "hmm", "sigh",
            "gasp", "scoff", "snicker", "cough", "ahem", "groan", "snort"
        };
        for (const char * c : kCues) {
            if (canon == c) return true;
        }
        return false;
    }

    static bool is_known_shorthand_mood(const std::string & tok) {
        static const char * const kMoods[] = {
            "default", "normal", "reset", "base",
            "dry", "smug", "sarc", "manic", "dark", "calm", "warm",
            "dramatic", "playful", "theatrical", "serious",
            "menacing", "cheerful", "intense", "whisper"
        };
        for (const char * m : kMoods) {
            if (tok == m) return true;
        }
        return false;
    }

    static bool is_reset_mood(const std::string & m) {
        return m == "default" || m == "normal" || m == "reset" || m == "base";
    }

    static std::string normalize_expressiveness(const std::string & raw) {
        const std::string e = to_lower_ascii(trim(raw));
        if (e == "steady" || e == "calm" || e == "flat" || e == "low") return "steady";
        if (e == "balanced" || e == "normal" || e == "default" || e == "medium") return "balanced";
        if (e == "expressive" || e == "lively" || e == "high" || e == "dynamic") return "expressive";
        return {};
    }

    // Canonicalize Reverb-TTS's 7 native languages to ISO 639-1 codes ("en","fr","de","es","it","pl","pt").
    // Returns "" for "auto"/"default"/"reset" or unknown tags.
    static std::string normalize_reverb_language(const std::string & raw) {
        std::string s = to_lower_ascii(trim(raw));
        if (s.empty() || s == "auto" || s == "default" || s == "reset" || s == "none") return {};
        for (char & c : s) {
            if (c == '_') c = '-';
        }
        if (s == "en" || s.rfind("en-", 0) == 0 || s == "english") return "en";
        if (s == "fr" || s.rfind("fr-", 0) == 0 || s == "french" || s == "francais" || s == "fran\xc3\xa7" "ais") return "fr";
        if (s == "de" || s.rfind("de-", 0) == 0 || s == "german" || s == "deutsch") return "de";
        if (s == "es" || s.rfind("es-", 0) == 0 || s == "spanish" || s == "espanol" || s == "espa\xc3\xb1" "ol") return "es";
        if (s == "it" || s.rfind("it-", 0) == 0 || s == "italian" || s == "italiano") return "it";
        if (s == "pl" || s.rfind("pl-", 0) == 0 || s == "polish" || s == "polski") return "pl";
        if (s == "pt" || s.rfind("pt-", 0) == 0 || s == "portuguese" || s == "portugues" || s == "portugu\xc3\xaa" "s") return "pt";
        return {};
    }

    static bool is_reverb_native_language(const std::string & code) {
        return code == "en" || code == "fr" || code == "de" ||
               code == "es" || code == "it" || code == "pl" || code == "pt";
    }

    // Canonicalize broad TTS languages (Reverb-TTS 7 + OmniVoice 600+, incl. Arabic dialects & Romanian).
    // Maps common names & ISO-2/ISO-3 tags to OmniVoice / Reverb canonical codes ("arb","arz","apc","ro",...).
    static std::string normalize_tts_language(const std::string & raw) {
        std::string s = to_lower_ascii(trim(raw));
        if (s.empty() || s == "auto" || s == "default" || s == "reset" || s == "none") return {};
        const std::string rev = normalize_reverb_language(s);
        if (!rev.empty()) return rev;
        for (char & c : s) {
            if (c == '_') c = '-';
        }
        // Arabic & major dialects (OmniVoice ISO 639-3 codes)
        if (s == "ar" || s == "arb" || s == "ar-sa" || s == "ar-msa" || s == "arabic" || s == "standard arabic") return "arb";
        if (s == "arz" || s == "ar-eg" || s == "egyptian" || s == "egyptian arabic") return "arz";
        if (s == "apc" || s == "ar-lb" || s == "ar-sy" || s == "ar-jo" || s == "ar-ps" || s == "levantine" || s == "levantine arabic") return "apc";
        if (s == "afb" || s == "ar-ae" || s == "ar-kw" || s == "ar-qa" || s == "ar-bh" || s == "gulf" || s == "gulf arabic") return "afb";
        if (s == "ary" || s == "ar-ma" || s == "moroccan" || s == "moroccan arabic") return "ary";
        if (s == "acm" || s == "ar-iq" || s == "iraqi" || s == "mesopotamian arabic") return "acm";
        if (s == "ars" || s == "najdi" || s == "najdi arabic") return "ars";
        if (s == "aeb" || s == "ar-tn" || s == "tunisian" || s == "tunisian arabic") return "aeb";
        if (s == "arq" || s == "ar-dz" || s == "algerian" || s == "algerian arabic") return "arq";
        if (s.rfind("ar-", 0) == 0) return "arb";
        // Romanian
        if (s == "ro" || s == "ron" || s == "rum" || s.rfind("ro-", 0) == 0 || s == "romanian" || s == "romana" || s == "rom\xc3\xa2n\xc4\x83") return "ro";
        // Bosnian, Croatian, Serbian (OmniVoice native IDs: bs / hr / sr)
        if (s == "bs" || s == "bos" || s.rfind("bs-", 0) == 0 || s == "bosnian" || s == "bosanski") return "bs";
        if (s == "hr" || s == "hrv" || s.rfind("hr-", 0) == 0 || s == "croatian" || s == "hrvatski" ||
            s == "hbs" || s == "sh" || s == "serbo-croatian") return "hr";
        if (s == "sr" || s == "srp" || s.rfind("sr-", 0) == 0 || s == "serbian" || s == "srpski" ||
            s == "\xd1\x81\xd1\x80\xd0\xbf\xd1\x81\xd0\xba\xd0\xb8") return "sr";
        // Other common OmniVoice languages
        if (s == "sl" || s == "slv" || s.rfind("sl-", 0) == 0 || s == "slovenian" || s == "slovene") return "sl";
        if (s == "mk" || s == "mkd" || s.rfind("mk-", 0) == 0 || s == "macedonian") return "mk";
        if (s == "bg" || s == "bul" || s.rfind("bg-", 0) == 0 || s == "bulgarian") return "bg";
        if (s == "cs" || s == "ces" || s == "cze" || s.rfind("cs-", 0) == 0 || s == "czech") return "cs";
        if (s == "sk" || s == "slk" || s == "slo" || s.rfind("sk-", 0) == 0 || s == "slovak") return "sk";
        if (s == "hu" || s == "hun" || s.rfind("hu-", 0) == 0 || s == "hungarian") return "hu";
        if (s == "ru" || s.rfind("ru-", 0) == 0 || s == "russian") return "ru";
        if (s == "uk" || s.rfind("uk-", 0) == 0 || s == "ukrainian") return "uk";
        if (s == "tr" || s.rfind("tr-", 0) == 0 || s == "turkish") return "tr";
        if (s == "el" || s.rfind("el-", 0) == 0 || s == "greek") return "el";
        if (s == "nl" || s.rfind("nl-", 0) == 0 || s == "dutch") return "nl";
        if (s == "he" || s == "iw" || s.rfind("he-", 0) == 0 || s == "hebrew") return "he";
        if (s == "fa" || s.rfind("fa-", 0) == 0 || s == "persian" || s == "farsi") return "fa";
        if (s == "ur" || s.rfind("ur-", 0) == 0 || s == "urdu") return "ur";
        if (s == "hi" || s.rfind("hi-", 0) == 0 || s == "hindi") return "hi";
        if (s == "ja" || s.rfind("ja-", 0) == 0 || s == "japanese") return "ja";
        if (s == "ko" || s.rfind("ko-", 0) == 0 || s == "korean") return "ko";
        if (s == "zh" || s.rfind("zh-", 0) == 0 || s == "chinese" || s == "mandarin") return "zh";
        if (s == "vi" || s.rfind("vi-", 0) == 0 || s == "vietnamese") return "vi";
        if (s == "th" || s.rfind("th-", 0) == 0 || s == "thai") return "th";
        // Pass through any clean 2-letter or 3-letter ISO 639-1/639-3 code for OmniVoice's 600+ languages
        if ((s.size() == 2 || s.size() == 3) &&
            std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= 'a' && c <= 'z'; })) {
            return s;
        }
        return {};
    }

    static bool is_reset_language(const std::string & raw) {
        const std::string s = to_lower_ascii(trim(raw));
        return s == "auto" || s == "default" || s == "reset" || s == "none";
    }

    // Check whether a bracketed token (without '[' ']') is one of k2-fsa/OmniVoice's native
    // inline non-verbal tags (synthesized directly by the model rather than spliced as WAV cues).
    static bool is_omnivoice_native_nonverbal_tag(const std::string & raw) {
        const std::string t = to_lower_ascii(trim(raw));
        static const char * const kNative[] = {
            "laughter", "sigh", "confirmation-en", "question-en",
            "question-ah", "question-oh", "question-ei", "question-yi",
            "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo",
            "dissatisfaction-hnn"
        };
        for (const char * k : kNative) {
            if (t == k) return true;
        }
        return false;
    }

    // Validate & normalize k2-fsa/OmniVoice Voice Design instruct attributes (matching upstream
    // omnivoice.py `_resolve_instruct`). Returns normalized comma-separated attributes when at least
    // one recognized attribute is present (gender, age, pitch, whisper, accent, or Chinese dialect),
    // or empty string when input is empty/reset/unrecognized free-form text.
    static std::string normalize_omnivoice_instruct(const std::string & raw) {
        std::string s = trim(raw);
        if (s.empty()) return {};
        const std::string low_all = to_lower_ascii(s);
        if (low_all == "none" || low_all == "default" || low_all == "reset") return {};

        static const char * const kValidEn[] = {
            "male", "female",
            "child", "teenager", "young adult", "middle-aged", "elderly",
            "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch",
            "whisper",
            "american accent", "british accent", "australian accent", "canadian accent",
            "indian accent", "chinese accent", "korean accent", "japanese accent",
            "portuguese accent", "russian accent"
        };
        static const char * const kValidZh[] = {
            "\xe7\x94\xb7", "\xe5\xa5\xb3",
            "\xe5\x84\xbf\xe7\xab\xa5", "\xe5\xb0\x91\xe5\xb9\xb4", "\xe9\x9d\x92\xe5\xb9\xb4",
            "\xe4\xb8\xad\xe5\xb9\xb4", "\xe8\x80\x81\xe5\xb9\xb4",
            "\xe6\x9e\x81\xe4\xbd\x8e\xe9\x9f\xb3\xe8\xb0\x83", "\xe4\xbd\x8e\xe9\x9f\xb3\xe8\xb0\x83",
            "\xe4\xb8\xad\xe9\x9f\xb3\xe8\xb0\x83", "\xe9\xab\x98\xe9\x9f\xb3\xe8\xb0\x83",
            "\xe6\x9e\x81\xe9\xab\x98\xe9\x9f\xb3\xe8\xb0\x83",
            "\xe8\x80\xb3\xe8\xaf\xad"
        };

        // Split on ASCII ',' or UTF-8 full-width '，' (0xEF 0xBC 0x8C)
        std::vector<std::string> parts;
        std::string cur;
        for (size_t i = 0; i < s.size(); ) {
            if (s[i] == ',') {
                parts.push_back(trim(cur));
                cur.clear();
                ++i;
            } else if (i + 2 < s.size() &&
                       static_cast<unsigned char>(s[i]) == 0xEF &&
                       static_cast<unsigned char>(s[i + 1]) == 0xBC &&
                       static_cast<unsigned char>(s[i + 2]) == 0x8C) {
                parts.push_back(trim(cur));
                cur.clear();
                i += 3;
            } else {
                cur.push_back(s[i++]);
            }
        }
        if (!cur.empty()) parts.push_back(trim(cur));

        std::string out;
        for (const auto & raw_part : parts) {
            if (raw_part.empty()) continue;
            std::string p = to_lower_ascii(raw_part);
            // Friendly aliases for upstream canonical tags
            if (p == "whispering" || p == "whispered" || p == "soft whisper" || p == "quiet whisper") p = "whisper";
            else if (p == "british") p = "british accent";
            else if (p == "american") p = "american accent";
            else if (p == "australian") p = "australian accent";
            else if (p == "canadian") p = "canadian accent";
            else if (p == "indian") p = "indian accent";

            bool ok = false;
            for (const char * v : kValidEn) {
                if (p == v) { ok = true; break; }
            }
            if (!ok) {
                for (const char * v : kValidZh) {
                    if (raw_part == v) { p = raw_part; ok = true; break; }
                }
            }
            if (ok) {
                if (!out.empty()) out += ", ";
                out += p;
            }
        }
        return out;
    }

    // Zero-dependency (<0.05 ms) broad TTS language detector covering Unicode scripts
    // (Arabic -> "arb", Russian/Cyrillic, Greek, Hebrew, Hindi, Korean, Japanese, Chinese),
    // Romanian ("ro"), plus all 7 Reverb-TTS languages ("en","fr","de","es","it","pl","pt").
    static std::string detect_tts_language(
        const std::string & text,
        const std::string & fallback = "en") {
        const std::string fb_norm = normalize_tts_language(fallback);
        const std::string fb      = fb_norm.empty() ? std::string("en") : fb_norm;
        if (text.empty()) return fb;

        // 1. Non-Latin Unicode script fast-path (unambiguous, 0% false triggers on English)
        int n_arabic = 0, n_persian_mark = 0, n_urdu_mark = 0;
        int n_cyrillic = 0, n_sr_cyr = 0, n_uk_cyr = 0, n_ru_only = 0;
        int n_greek = 0, n_hebrew = 0, n_devanagari = 0;
        int n_hangul = 0, n_kana = 0, n_cjk = 0;
        int n_pl_only = 0, n_west_eu_diac = 0, n_bcs_diac = 0;
        bool has_bcs_unique = false;
        float ro_score = 0.0f;
        float bcs_score = 0.0f;
        bool has_ro_unique = false;
        std::vector<std::string> latin_words;
        std::string cur_w;
        std::string cyr_lower;
        auto flush_word_buf = [&]() {
            if (!cur_w.empty()) {
                latin_words.push_back(cur_w);
                cur_w.clear();
            }
        };

        const size_t n = text.size();
        for (size_t i = 0; i < n; ) {
            const unsigned char b0 = static_cast<unsigned char>(text[i]);
            uint32_t cp = b0;
            size_t len = 1;
            if (b0 < 0x80) {
                if (std::isalpha(b0)) cur_w.push_back(static_cast<char>(std::tolower(b0)));
                else flush_word_buf();
                if (b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '.' || b0 == ',' || b0 == '!' || b0 == '?') {
                    if (!cyr_lower.empty() && cyr_lower.back() != ' ') cyr_lower.push_back(' ');
                }
                ++i;
                continue;
            } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((static_cast<uint32_t>(b0 & 0x1F)) << 6) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F));
                len = 2;
            } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((static_cast<uint32_t>(b0 & 0x0F)) << 12) |
                     ((static_cast<uint32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F)) << 6) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(text[i + 2]) & 0x3F));
                len = 3;
            } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((static_cast<uint32_t>(b0 & 0x07)) << 18) |
                     ((static_cast<uint32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F)) << 12) |
                     ((static_cast<uint32_t>(static_cast<unsigned char>(text[i + 2]) & 0x3F)) << 6) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(text[i + 3]) & 0x3F));
                len = 4;
            }
            const size_t cp_start = i;
            i += len;

            // Non-Latin scripts
            if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) || (cp >= 0x08A0 && cp <= 0x08FF)) {
                ++n_arabic;
                if (cp == 0x067E || cp == 0x0686 || cp == 0x0698 || cp == 0x06AF || cp == 0x06CC) ++n_persian_mark;
                if (cp == 0x0679 || cp == 0x0688 || cp == 0x0691 || cp == 0x06D2 || cp == 0x06BA) ++n_urdu_mark;
                flush_word_buf();
                continue;
            }
            if (cp >= 0x0400 && cp <= 0x04FF) {
                ++n_cyrillic;
                // Serbian Cyrillic unique letters: Ђ/ђ, Ј/ј, Љ/љ, Њ/њ, Ћ/ћ, Џ/џ
                if (cp == 0x0402 || cp == 0x0452 || cp == 0x0408 || cp == 0x0458 ||
                    cp == 0x0409 || cp == 0x0459 || cp == 0x040A || cp == 0x045A ||
                    cp == 0x040B || cp == 0x045B || cp == 0x040F || cp == 0x045F) {
                    ++n_sr_cyr;
                }
                // Ukrainian Cyrillic unique letters: Є/є, І/і, Ї/ї, Ґ/ґ
                if (cp == 0x0404 || cp == 0x0454 || cp == 0x0406 || cp == 0x0456 ||
                    cp == 0x0407 || cp == 0x0457 || cp == 0x0490 || cp == 0x0491) {
                    ++n_uk_cyr;
                }
                // Russian letters absent from Serbian Cyrillic: Ё/ё, Й/й, Щ/щ, Ъ/ъ, Ы/ы, Ь/ь, Э/э, Ю/ю, Я/я
                if (cp == 0x0401 || cp == 0x0451 || cp == 0x0419 || cp == 0x0439 ||
                    cp == 0x0429 || cp == 0x0449 || cp == 0x042A || cp == 0x044A ||
                    cp == 0x042B || cp == 0x044B || cp == 0x042C || cp == 0x044C ||
                    cp == 0x042D || cp == 0x044D || cp == 0x042E || cp == 0x044E ||
                    cp == 0x042F || cp == 0x044F) {
                    ++n_ru_only;
                }
                // Normalize Cyrillic uppercase (0x0410..0x042F -> +0x20, 0x0400..0x040F -> +0x50) for word check
                uint32_t lcp = cp;
                if (cp >= 0x0410 && cp <= 0x042F) lcp = cp + 0x20;
                else if (cp >= 0x0400 && cp <= 0x040F) lcp = cp + 0x50;
                if (lcp >= 0x0400 && lcp <= 0x04FF) {
                    cyr_lower.push_back(static_cast<char>(0xC0 | (lcp >> 6)));
                    cyr_lower.push_back(static_cast<char>(0x80 | (lcp & 0x3F)));
                } else {
                    cyr_lower.append(text, cp_start, len);
                }
                flush_word_buf();
                continue;
            }
            if (cp >= 0x0370 && cp <= 0x03FF) { ++n_greek; flush_word_buf(); continue; }
            if (cp >= 0x0590 && cp <= 0x05FF) { ++n_hebrew; flush_word_buf(); continue; }
            if (cp >= 0x0900 && cp <= 0x097F) { ++n_devanagari; flush_word_buf(); continue; }
            if (cp >= 0xAC00 && cp <= 0xD7AF) { ++n_hangul; flush_word_buf(); continue; }
            if (cp >= 0x3040 && cp <= 0x30FF) { ++n_kana; flush_word_buf(); continue; }
            if (cp >= 0x4E00 && cp <= 0x9FFF) { ++n_cjk; flush_word_buf(); continue; }

            // Latin diacritics: Romanian, Bosnian/Croatian/Serbian (Gaj's Latin), Polish-only, West-EU guards
            switch (cp) {
                // Romanian unique
                case 0x0102: case 0x0103: // Ă / ă
                    ro_score += 5.5f; has_ro_unique = true; cur_w.push_back('a'); break;
                case 0x0218: case 0x0219: // Ș / ș
                    ro_score += 6.0f; has_ro_unique = true; cur_w.push_back('s'); break;
                case 0x021A: case 0x021B: // Ț / ț
                    ro_score += 6.0f; has_ro_unique = true; cur_w.push_back('t'); break;
                case 0x015E: case 0x015F: // Ş / ş
                    ro_score += 3.5f; has_ro_unique = true; cur_w.push_back('s'); break;
                case 0x0162: case 0x0163: // Ţ / ţ
                    ro_score += 4.5f; has_ro_unique = true; cur_w.push_back('t'); break;
                case 0x00C2: case 0x00E2: // Â / â
                    ro_score += 1.2f; cur_w.push_back('a'); break;
                case 0x00CE: case 0x00EE: // Î / î
                    ro_score += 1.8f; cur_w.push_back('i'); break;

                // Bosnian / Croatian / Serbian Gaj's Latin diacritics (đ, č, š, ž, ć)
                case 0x0110: case 0x0111: // Đ / đ (unique to BCS among European languages)
                    bcs_score += 6.0f; ++n_bcs_diac; has_bcs_unique = true; cur_w.push_back('d'); break;
                case 0x010C: case 0x010D: // Č / č
                    bcs_score += 4.0f; ++n_bcs_diac; cur_w.push_back('c'); break;
                case 0x0160: case 0x0161: // Š / š
                    bcs_score += 4.0f; ++n_bcs_diac; cur_w.push_back('s'); break;
                case 0x017D: case 0x017E: // Ž / ž
                    bcs_score += 4.0f; ++n_bcs_diac; cur_w.push_back('z'); break;
                case 0x0106: case 0x0107: // Ć / ć (shared with Polish; disambiguated via n_pl_only + BCS words)
                    bcs_score += 2.5f; ++n_bcs_diac; cur_w.push_back('c'); break;

                // Polish-only diacritics (absent in Bosnian/Croatian/Serbian)
                case 0x0104: case 0x0105: // Ą / ą
                case 0x0118: case 0x0119: // Ę / ę
                case 0x0141: case 0x0142: // Ł / ł
                case 0x0143: case 0x0144: // Ń / ń
                case 0x015A: case 0x015B: // Ś / ś
                case 0x0179: case 0x017A: // Ź / ź
                case 0x017B: case 0x017C: // Ż / ż
                case 0x00D3: case 0x00F3: // Ó / ó
                    ++n_pl_only; flush_word_buf(); break;

                // Western European diacritics absent in Bosnian/Croatian/Serbian
                case 0x00C0: case 0x00E0: case 0x00C1: case 0x00E1:
                case 0x00C3: case 0x00E3: case 0x00C4: case 0x00E4:
                case 0x00C7: case 0x00E7: case 0x00C8: case 0x00E8:
                case 0x00C9: case 0x00E9: case 0x00CA: case 0x00EA:
                case 0x00CB: case 0x00EB: case 0x00D1: case 0x00F1:
                case 0x00D5: case 0x00F5: case 0x00D6: case 0x00F6:
                case 0x00DC: case 0x00FC: case 0x00DF:
                case 0x00A1: case 0x00BF: case 0x0152: case 0x0153:
                    ++n_west_eu_diac; flush_word_buf(); break;

                default:
                    flush_word_buf(); break;
            }
        }
        flush_word_buf();

        if (n_arabic >= 2) {
            if (n_urdu_mark >= 2 && n_urdu_mark > n_persian_mark) return "ur";
            if (n_persian_mark >= 2) return "fa";
            return "arb";
        }
        if (n_cyrillic >= 2) {
            if (n_uk_cyr >= 1 && n_sr_cyr == 0) return "uk";
            if (n_sr_cyr >= 1 && n_ru_only == 0) return "sr";
            if (n_ru_only == 0 && !cyr_lower.empty()) {
                // Catch short Serbian Cyrillic phrases that happen not to include ђ/ј/љ/њ/ћ/џ
                const std::string padded = " " + cyr_lower + " ";
                static const char * const kSrCyrWords[] = {
                    " \xd0\xb4\xd0\xbe\xd0\xb1\xd0\xb0\xd1\x80 ", // добар
                    " \xd0\xb4\xd0\xb0\xd0\xbd\xd0\xb0\xd1\x81 ", // данас
                    " \xd0\xb7\xd0\xb4\xd1\x80\xd0\xb0\xd0\xb2\xd0\xbe ", // здраво
                    " \xd1\x85\xd0\xb2\xd0\xb0\xd0\xbb\xd0\xb0 ", // хвала
                    " \xd0\xba\xd0\xb0\xd0\xba\xd0\xbe ",         // како
                    " \xd1\x81\xd0\xb2\xd0\xb5 ",                 // све
                    " \xd1\x81\xd1\x82\xd0\xb5 ",                 // сте
                    " \xd1\x81\xd0\xbc\xd0\xbe ",                 // смо
                    " \xd1\x81\xd1\x83 ",                         // су
                    " \xd0\xbc\xd0\xbe\xd0\xbb\xd0\xb8\xd0\xbc ", // молим
                    " \xd0\xbe\xd0\xb4\xd0\xbb\xd0\xb8\xd1\x87\xd0\xbd\xd0\xbe ", // одлично
                    " \xd1\x81\xd1\x80\xd0\xbf\xd1\x81\xd0\xba\xd0\xb8 ", // српски
                    " \xd0\xb4\xd0\xbe\xd0\xb1\xd1\x80\xd0\xbe ", // добро
                    " \xd0\xbf\xd1\x83\xd0\xbd\xd0\xbe ",         // пуно
                    " \xd1\x81\xd0\xb2\xd0\xb5\xd1\x82\xd0\xbb\xd0\xb0 ", // светла
                    " \xd1\x81\xd0\xb2\xd0\xb5\xd1\x82\xd0\xbb\xd0\xbe ", // светло
                    " \xd0\xbd\xd0\xb0\xd1\x80\xd0\xb0\xd0\xb2\xd0\xbd\xd0\xbe ", // наравно
                    nullptr
                };
                int sr_hits = 0;
                for (size_t k = 0; kSrCyrWords[k]; ++k) {
                    if (padded.find(kSrCyrWords[k]) != std::string::npos) ++sr_hits;
                }
                if (sr_hits >= 1) return "sr";
            }
            return "ru";
        }
        if (n_greek >= 2) return "el";
        if (n_hebrew >= 2) return "he";
        if (n_devanagari >= 2) return "hi";
        if (n_hangul >= 2) return "ko";
        if (n_kana >= 2) return "ja";
        if (n_cjk >= 2) return "zh";

        // 2. Romanian Latin-script stopword scoring (handles both diacritic and ASCII-typed Romanian)
        static const char * const kRoStrong[] = {
            "este","sunt","pentru","daca","cand","unde","acest","aceasta","aceste","acesti",
            "fost","foarte","multumesc","buna","ziua","seara","noapte","romana","romania","bine",
            "dinozaurii","pamantul","pamant","milioane","timp","ani","sau","dar","doar","acum",
            "aici","acolo","mereu","niciodata","toate","toti","putin","mult","multi","multe",
            "poate","putem","vreau","trebuie","fara","despre","intre","dupa","inainte","atunci",
            "deci","inca","nici","nimic","cine","ceva","cum","mai","lui","lor","meu","mea","tau",
            "noastra","nostru","voastra","vostru","sunteti","suntem","erau","eram","avea","avem", nullptr
        };
        static const char * const kRoLight[] = {
            "care","si","in","cu","din","la","pe","de","un","o","nu","da","ca","ce","se","sa","te","rog","va","ne","ma", nullptr
        };
        // Unmistakably English words & contraction stems (strictly excludes BCS/Romanian homographs like i/a/in/on/do/to/no/me)
        static const char * const kEnGuard[] = {
            "the","and","an","of","is","are","was","were","been","being","have","has","had",
            "that","this","these","those","there","here","with","from","for","about","into","over",
            "under","after","before","through","out","off","down","you","your","they","them","their",
            "she","her","him","his","our","its","my","will","would","can","could","should","shall",
            "must","might","not","but","what","when","where","which","who","why","how","yes","yeah",
            "okay","just","now","get","got","give","tell","told","work","name","room","order","soul",
            "make","made","take","took","know","think","want","need","like","good","great","right",
            "well","very","more","most","some","every","any","only","also","back","even","still",
            "already","never","always","turn","lights","light","timer","weather","alarm","please",
            "hello","thanks","thank","sorry","jarvis","joker","sir","today","tomorrow","minutes",
            "degrees","kitchen","bedroom","house","home","don","doesn","didn","won","isn","aren",
            "wasn","weren","haven","hasn","couldn","wouldn","shouldn", nullptr
        };
        float en_guard_score = 0.0f;
        for (const auto & w : latin_words) {
            for (size_t k = 0; kEnGuard[k]; ++k) {
                if (w == kEnGuard[k]) { en_guard_score += 2.2f; break; }
            }
            bool hit = false;
            for (size_t k = 0; kRoStrong[k]; ++k) {
                if (w == kRoStrong[k]) { ro_score += 2.6f; hit = true; break; }
            }
            if (!hit) {
                for (size_t k = 0; kRoLight[k]; ++k) {
                    if (w == kRoLight[k]) { ro_score += 0.8f; break; }
                }
            }
        }
        if (latin_words.size() == 1 && en_guard_score < 0.1f &&
            (latin_words[0] == "multumesc" || latin_words[0] == "buna")) {
            return "ro";
        }
        if ((has_ro_unique && ro_score >= 5.0f && ro_score > en_guard_score * 1.4f + 1.5f) ||
            (latin_words.size() >= 2 && ro_score >= 5.0f && ro_score > en_guard_score * 1.5f + 2.0f && n_bcs_diac == 0)) {
            return "ro";
        }

        // 3. Bosnian / Croatian / Serbian Latin-script detection (Gaj's Latin đ/č/š/ž/ć + BCS vocabulary)
        // Guarded against Polish-only diacritics (ł/ą/ę/ń/ś/ź/ż/ó), West-EU diacritics, and English.
        if (n_pl_only == 0 && (n_bcs_diac > 0 || n_west_eu_diac == 0)) {
            static const char * const kBcsStrong[] = {
                "dobar","dobro","dobra","danas","sutra","jucer","juce","zdravo","pozdrav","hvala",
                "molim","kako","zasto","gdje","gde","kada","ovdje","ovde","tamo","uvijek","uvek",
                "nikad","nikada","nista","nesto","neko","netko","nitko","niko","svi","sve",
                "svjetlo","svjetla","svetlo","svetla","kuhinja","kuhinji","soba","sobi","kuca","kuci",
                "vrijeme","vreme","temperatura","stupanj","stupnja","stupnjeva","stepen","stepeni",
                "ukljuceno","ukljucena","iskljuceno","iskljucena","odlicno","izvrsno","naravno",
                "moze","mozemo","hocu","zelim","treba","trebam","imam","imas","imamo","nema",
                "nije","nisam","jeste","jesam","smo","ste","jesu","biti","bilo","bila","bio",
                "radim","radi","rade","znam","znas","razumijem","razumem","govorim","pricam",
                "cujem","vidim","bosanski","hrvatski","srpski","bosna","hrvatska","srbija",
                "covjek","covek","ljudi","dijete","dete","rijec","rec","mlijeko","mleko",
                "hljeb","hleb","kruh","voz","vlak","tjedan","sedmica","nedelja","nedjelja",
                "tisuca","hiljada","sto","sta","tko","koji","koja","koje","ovaj","ova","ovo",
                "taj","moj","moja","moje","tvoj","tvoja","nas","nasa","vas","vasa",
                "samo","vec","jos","ali","ili","ako","dok","jer","nego","prema","izmedu",
                "poslije","posle","prije","sada","ovako","tako","vrlo","jako","malo",
                "mnogo","puno","lijepo","lepo","dobrodosli","laku","noc","jutro","vece","vecer",
                "dovidjenja","dovidenja","dnevnom","dnevnoj","boravku","bok","cao","selam","merhaba",
                "kahva","kava","kafa","stanje","ured","redu","molimo","izvoli","izvolite", nullptr
            };
            static const char * const kBcsLight[] = {
                "to","ta","pre","je","su","sam","si","se","da","ne","na","za","od","do","iz","sa","po","uz",
                "bi","ce","cu","ces","cemo","cete","mi","ti","vi","on","ona","ono","oni",
                "mu","ga","joj","ih","nam","vam","kod","bez","kao","u","i", nullptr
            };
            static const char * const kBsMarkers[] = {
                "bosanski","bosna","selam","merhaba","kahva","hljeb","hiljada","sedmica","voz",
                "sta","neko","niko","ba","bolan","jarane","mahala","avlija","komsija","amidza",
                "dajdza","rahat","haber","bajram","sarajevo","mostar","tuzla","zenica", nullptr
            };
            static const char * const kHrMarkers[] = {
                "hrvatski","hrvatska","bok","tko","netko","nitko","tisuca","vlak","kruh","tjedan",
                "izvrsno","stupanj","stupnja","stupnjeva","glazba","kazaliste","knjiznica",
                "kolodvor","zrak","otok","sveuciliste","susjed","opcenito","jucer","boravku",
                "kava","zagreb","split","rijeka","osijek", nullptr
            };
            static const char * const kSrMarkers[] = {
                "srpski","srbija","beograd","novi","sad","bre","cao","gde","ovde","uvek","lepo",
                "rec","dete","mleko","svetlo","svetla","posle","pre","razumem","hleb","nedelja",
                "stepen","stepeni","juce","covek","vreme","devojka","pesma","reka","sneg",
                "zvezda","kafa","dnevnoj","sobi","ponedeljak","sreda", nullptr
            };

            int bcs_strong_hits = 0;
            float bs_bias = 0.0f, hr_bias = 0.0f, sr_bias = 0.0f;
            for (const auto & w : latin_words) {
                bool hit = false;
                for (size_t k = 0; kBcsStrong[k]; ++k) {
                    if (w == kBcsStrong[k]) { bcs_score += 2.8f; ++bcs_strong_hits; hit = true; break; }
                }
                if (!hit) {
                    for (size_t k = 0; kBcsLight[k]; ++k) {
                        if (w == kBcsLight[k]) { bcs_score += 0.7f; break; }
                    }
                }
                for (size_t k = 0; kBsMarkers[k]; ++k) if (w == kBsMarkers[k]) { bs_bias += 2.0f; break; }
                for (size_t k = 0; kHrMarkers[k]; ++k) if (w == kHrMarkers[k]) { hr_bias += 2.0f; break; }
                for (size_t k = 0; kSrMarkers[k]; ++k) if (w == kSrMarkers[k]) { sr_bias += 2.0f; break; }
            }

            auto pick_bcs_dialect = [&]() -> std::string {
                if (bs_bias > hr_bias && bs_bias > sr_bias) return "bs";
                if (sr_bias > hr_bias && sr_bias > bs_bias) return "sr";
                if (hr_bias > 0.0f) return "hr";
                // Default shared/neutral Ijekavian BCS to "hr" (2,795 h in OmniVoice vs 691 h bs)
                return "hr";
            };

            if (latin_words.size() == 1 && en_guard_score < 0.1f) {
                const auto & w0 = latin_words[0];
                if (w0 == "hvala" || w0 == "zdravo" || w0 == "dovidjenja" || w0 == "dovidenja" ||
                    w0 == "odlicno" || w0 == "izvrsno" || w0 == "naravno" || w0 == "molim" ||
                    w0 == "pozdrav" || w0 == "bok" || w0 == "cao" || w0 == "selam" || w0 == "merhaba") {
                    return pick_bcs_dialect();
                }
            }
            const bool bcs_by_unique = has_bcs_unique && bcs_score >= 6.0f && bcs_score > en_guard_score * 1.4f + 1.5f;
            const bool bcs_by_diac   = (n_bcs_diac >= 1) && (bcs_strong_hits >= 1) &&
                                       bcs_score >= 5.5f && bcs_score > en_guard_score * 1.4f + 1.5f;
            const bool bcs_by_words  = (latin_words.size() >= 2) && (bcs_strong_hits >= 2) &&
                                       bcs_score >= 5.5f && bcs_score > en_guard_score * 1.5f + 2.0f;
            if (bcs_by_unique || bcs_by_diac || bcs_by_words) {
                return pick_bcs_dialect();
            }
        }

        // 4. Fall back to the 7-language Reverb-TTS Latin detector
        return detect_reverb_language(text, is_reverb_native_language(fb) ? fb : std::string("en"));
    }

    // Lightweight (<0.05 ms, zero-dependency) 7-language detector for Reverb-TTS (en, fr, de, es, it, pl, pt).
    // Uses UTF-8 diacritics + closed-class stopwords with a strict safety margin over English so
    // English smart-home turns and English sentences with occasional loanwords never false-trigger.
    static std::string detect_reverb_language(
        const std::string & text,
        const std::string & fallback = "en") {
        const std::string fb_norm = normalize_reverb_language(fallback);
        const std::string fb      = fb_norm.empty() ? std::string("en") : fb_norm;
        if (text.empty()) return fb;

        enum LangIdx { kEn = 0, kFr = 1, kEs = 2, kIt = 3, kDe = 4, kPl = 5, kPt = 6, kN = 7 };
        static constexpr const char * kCodes[kN] = {"en", "fr", "es", "it", "de", "pl", "pt"};
        float score[kN] = {0, 0, 0, 0, 0, 0, 0};

        bool has_unique_non_en_char = false;
        std::vector<std::string> words;
        std::string cur_word;
        int fr_elisions = 0;

        auto flush_word = [&]() {
            if (!cur_word.empty()) {
                words.push_back(cur_word);
                cur_word.clear();
            }
        };

        const size_t n = text.size();
        for (size_t i = 0; i < n; ) {
            const unsigned char c0 = static_cast<unsigned char>(text[i]);
            if (c0 < 0x80) {
                if (std::isalpha(c0)) {
                    cur_word.push_back(static_cast<char>(std::tolower(c0)));
                } else if (c0 == '\'' || c0 == '`') {
                    // Detect French elisions: l', d', c', j', n', qu', s', m', t'
                    if ((cur_word == "l" || cur_word == "d" || cur_word == "c" || cur_word == "j" ||
                         cur_word == "n" || cur_word == "qu" || cur_word == "s" || cur_word == "m" ||
                         cur_word == "t") && i + 1 < n && std::isalpha(static_cast<unsigned char>(text[i + 1]))) {
                        ++fr_elisions;
                    }
                    flush_word();
                } else {
                    flush_word();
                }
                ++i;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
                const uint32_t cp = ((static_cast<uint32_t>(c0 & 0x1F)) << 6) |
                                    (static_cast<uint32_t>(static_cast<unsigned char>(text[i + 1]) & 0x3F));
                i += 2;
                switch (cp) {
                    // Spanish inverted punctuation
                    case 0x00A1: case 0x00BF:
                        score[kEs] += 5.0f; has_unique_non_en_char = true; flush_word(); break;
                    // French guillemets
                    case 0x00AB: case 0x00BB:
                        score[kFr] += 2.5f; flush_word(); break;
                    // German sharp s
                    case 0x00DF:
                        score[kDe] += 6.0f; has_unique_non_en_char = true; cur_word += "ss"; break;
                    // German umlauts
                    case 0x00C4: case 0x00E4:
                        score[kDe] += 3.5f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x00D6: case 0x00F6:
                        score[kDe] += 3.5f; has_unique_non_en_char = true; cur_word.push_back('o'); break;
                    case 0x00DC: case 0x00FC:
                        score[kDe] += 3.0f; score[kEs] += 0.5f; has_unique_non_en_char = true; cur_word.push_back('u'); break;
                    // Spanish n-tilde
                    case 0x00D1: case 0x00F1:
                        score[kEs] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('n'); break;
                    // Portuguese tilde vowels
                    case 0x00C3: case 0x00E3:
                        score[kPt] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x00D5: case 0x00F5:
                        score[kPt] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('o'); break;
                    // French / Portuguese cedilla
                    case 0x00C7: case 0x00E7:
                        score[kFr] += 2.5f; score[kPt] += 2.5f; has_unique_non_en_char = true; cur_word.push_back('c'); break;
                    // French oe ligature
                    case 0x0152: case 0x0153:
                        score[kFr] += 4.5f; has_unique_non_en_char = true; cur_word += "oe"; break;
                    // Polish unique letters
                    case 0x0104: case 0x0105:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('a'); break;
                    case 0x0106: case 0x0107:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('c'); break;
                    case 0x0118: case 0x0119:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('e'); break;
                    case 0x0141: case 0x0142:
                        score[kPl] += 5.0f; has_unique_non_en_char = true; cur_word.push_back('l'); break;
                    case 0x0143: case 0x0144:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('n'); break;
                    case 0x015A: case 0x015B:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('s'); break;
                    case 0x0179: case 0x017A: case 0x017B: case 0x017C:
                        score[kPl] += 4.5f; has_unique_non_en_char = true; cur_word.push_back('z'); break;
                    // Shared Romance / Polish accents (smaller weights, disambiguated by stopwords)
                    case 0x00C9: case 0x00E9: // e-acute (fr, es, pt)
                        score[kFr] += 1.4f; score[kEs] += 0.8f; score[kPt] += 0.8f; cur_word.push_back('e'); break;
                    case 0x00C8: case 0x00E8: // e-grave (fr, it)
                        score[kFr] += 1.5f; score[kIt] += 1.5f; cur_word.push_back('e'); break;
                    case 0x00CA: case 0x00EA: // e-circumflex (fr, pt)
                        score[kFr] += 1.5f; score[kPt] += 1.5f; cur_word.push_back('e'); break;
                    case 0x00C0: case 0x00E0: // a-grave (fr, it, pt)
                        score[kFr] += 1.3f; score[kIt] += 1.3f; score[kPt] += 0.6f; cur_word.push_back('a'); break;
                    case 0x00C2: case 0x00E2: // a-circumflex (fr, pt)
                        score[kFr] += 1.3f; score[kPt] += 1.3f; cur_word.push_back('a'); break;
                    case 0x00C1: case 0x00E1: // a-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('a'); break;
                    case 0x00CD: case 0x00ED: // i-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('i'); break;
                    case 0x00CC: case 0x00EC: // i-grave (it)
                        score[kIt] += 2.0f; cur_word.push_back('i'); break;
                    case 0x00CE: case 0x00EE: // i-circumflex (fr)
                        score[kFr] += 2.0f; cur_word.push_back('i'); break;
                    case 0x00D3: case 0x00F3: // o-acute (es, pt, pl)
                        score[kEs] += 1.0f; score[kPt] += 1.0f; score[kPl] += 1.2f; cur_word.push_back('o'); break;
                    case 0x00D2: case 0x00F2: // o-grave (it)
                        score[kIt] += 2.0f; cur_word.push_back('o'); break;
                    case 0x00D4: case 0x00F4: // o-circumflex (fr, pt)
                        score[kFr] += 1.5f; score[kPt] += 1.5f; cur_word.push_back('o'); break;
                    case 0x00DA: case 0x00FA: // u-acute (es, pt)
                        score[kEs] += 1.2f; score[kPt] += 1.2f; cur_word.push_back('u'); break;
                    case 0x00D9: case 0x00F9: // u-grave (fr, it)
                        score[kFr] += 1.5f; score[kIt] += 1.5f; cur_word.push_back('u'); break;
                    case 0x00DB: case 0x00FB: // u-circumflex (fr)
                        score[kFr] += 2.0f; cur_word.push_back('u'); break;
                    default:
                        flush_word(); break;
                }
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
                // Handle curly apostrophe U+2019 (E2 80 99) for French elisions (d'années)
                if (c0 == 0xE2 && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
                    (static_cast<unsigned char>(text[i + 2]) == 0x99 || static_cast<unsigned char>(text[i + 2]) == 0x98)) {
                    if ((cur_word == "l" || cur_word == "d" || cur_word == "c" || cur_word == "j" ||
                         cur_word == "n" || cur_word == "qu" || cur_word == "s" || cur_word == "m" ||
                         cur_word == "t") && i + 3 < n) {
                        ++fr_elisions;
                    }
                }
                flush_word();
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
                flush_word();
                i += 4;
            } else {
                flush_word();
                ++i;
            }
        }
        flush_word();

        score[kFr] += static_cast<float>(fr_elisions) * 2.5f;

        auto in_list = [](const std::string & w, const char * const * arr) -> bool {
            for (size_t idx = 0; arr[idx] != nullptr; ++idx) {
                if (w == arr[idx]) return true;
            }
            return false;
        };

        static const char * const kEnStrong[] = {
            "the","and","an","of","is","are","was","were","been","being","have","has","had",
            "that","this","these","those","there","here","with","from","for","about","into",
            "over","under","after","before","through","out","off","down","you","your","they",
            "them","their","she","her","him","his","our","its","my","will","would","can","could",
            "should","shall","must","might","not","but","what","when","where","how","why","which",
            "who","yes","yeah","okay","just","now","go","going","bed","nothing","something",
            "everything","anything","time","work","get","got","give","tell","told","make","made",
            "take","took","know","think","want","need","like","great","right","well","very","more",
            "most","some","every","any","only","also","back","even","still","already","never",
            "always","room","name","order","soul","house","home","sir","sorry","turn","lights",
            "light","timer","weather","alarm","set","please","hello","thanks","thank","jarvis",
            "joker","ready","done","good","morning","evening","night","today","tomorrow","minutes",
            "seconds","degrees","percent","temperature","kitchen","bedroom","living","office",
            "don","doesn","didn","won","isn","aren","wasn","weren","haven","hasn","couldn",
            "wouldn","shouldn", nullptr
        };
        static const char * const kFrStrong[] = {
            "les","des","une","est","sont","dans","pour","avec","sur","pas","plus","mais","nous",
            "vous","ils","elles","ont","qui","cette","ces","tout","tous","bonjour","bonsoir","merci",
            "oui","aussi","pendant","terre","annees","tres","bien","etre","avoir","faire","comme",
            "sans","sous","chez","encore","toujours","vraiment","beaucoup","pourquoi","comment","quand",
            "aujourd","hui","voici","voila","cest","rien","jamais","maintenant","depuis","alors","donc",
            "aux","leur","leurs","notre","votre","etait","etaient","ete","peut","peuvent","fait", nullptr
        };
        static const char * const kFrLight[] = {"le","la","un","de","du","au","en","ne","se","ce","que","par","ou","et","ca","va", nullptr};

        static const char * const kEsStrong[] = {
            "los","las","una","unos","unas","son","esta","estan","para","con","sin","sobre","pero",
            "como","cuando","donde","porque","muy","mas","todo","todos","hola","gracias","bueno",
            "buenos","buenas","dias","noches","tambien","tiene","tienen","hacer","puede","pueden",
            "este","estos","estas","desde","hasta","entre","durante","millones","anos","tierra",
            "aqui","ahora","siempre","nunca","quien","cual","solo","estan","fueron","habia","habian",
            "estoy","eres","somos","tengo","tenemos","quiero","puedo","mucho","muchos","estaba", nullptr
        };
        static const char * const kEsLight[] = {"el","la","un","de","del","al","en","es","no","se","que","por","su","sus","y","o", nullptr};

        static const char * const kItStrong[] = {
            "gli","dei","delle","degli","della","dello","nel","nella","nei","nelle","sul","sulla",
            "tra","fra","che","piu","anche","come","quando","dove","perche","sono","siamo","siete",
            "hanno","era","erano","stato","stata","questo","questa","questi","queste","ciao","grazie",
            "buongiorno","buonasera","molto","tutto","tutti","sempre","bene","fare","puo","possono",
            "anni","milioni","durante","terra","per","con","dal","dalla","alla","allo","quello","quella",
            "ogni","cosi","allora","quindi","ancora","mai","qui","ora","adesso","essere","avere", nullptr
        };
        static const char * const kItLight[] = {"il","lo","la","le","un","una","uno","di","da","in","su","non","ma","si","se","ci","vi","ed", nullptr};

        static const char * const kDeStrong[] = {
            "der","die","das","den","dem","des","ein","eine","einen","einem","einer","und","oder",
            "aber","nicht","ist","sind","war","waren","hat","haben","wird","werden","mit","von",
            "zum","zur","auf","aus","bei","nach","uber","ueber","fur","fuer","durch","gegen","ohne",
            "wir","ihr","sie","ich","dich","mich","sich","auch","noch","schon","sehr","viel","wie",
            "wer","wo","wann","warum","hallo","danke","bitte","guten","morgen","abend","jahre",
            "millionen","erde","dass","weil","wenn","dann","hier","immer","alle","alles","kann","konnen", nullptr
        };
        static const char * const kDeLight[] = {"zu","im","am","an","in","es","er","so","ja","da","um","ab", nullptr};

        static const char * const kPlStrong[] = {
            "nie","sie","jest","jak","tak","ale","czy","przez","oraz","dla","bez","pod","nad",
            "przy","przed","gdzie","kiedy","dlaczego","bardzo","wszystko","tylko","jeszcze","juz",
            "moze","bedzie","bylo","byli","dzien","dobry","dziekuje","prosze","czesc","milionow",
            "ziemie","ziemia","ktory","ktora","ktore","ktorych","tego","tej","tym","tych","jego","jej",
            "nas","was","ich","mnie","tobie","sobie","mozesz","mozna","trzeba","zawsze","nigdy","teraz", nullptr
        };
        static const char * const kPlLight[] = {"sa","ze","na","do","od","we","za","co","kto","po","to","w","z","i","o","lat", nullptr};

        static const char * const kPtStrong[] = {
            "uns","umas","dos","das","nos","nas","pelo","pela","pelos","pelas","com","sem","para",
            "sobre","mas","nao","sim","como","quando","onde","porque","muito","mais","todo","todos",
            "tambem","tem","sao","foi","foram","esta","estao","este","estes","estas","isso","isto",
            "ola","obrigado","obrigada","bom","dia","boa","noite","tudo","bem","fazer","pode","podem",
            "milhoes","anos","terra","durante","voce","voces","eles","elas","aqui","agora","sempre",
            "nunca","ainda","entao","depois","antes","entre","ate","desde","estava","eram","ser","ter", nullptr
        };
        static const char * const kPtLight[] = {"os","as","um","uma","de","do","da","em","no","na","por","que","ou","se","eu","ao", nullptr};

        int strong_hits[kN] = {0, 0, 0, 0, 0, 0, 0};
        for (const auto & w : words) {
            if (in_list(w, kEnStrong)) { score[kEn] += 2.2f; ++strong_hits[kEn]; }
            if (in_list(w, kFrStrong)) { score[kFr] += 2.2f; ++strong_hits[kFr]; }
            else if (in_list(w, kFrLight)) score[kFr] += 0.8f;
            if (in_list(w, kEsStrong)) { score[kEs] += 2.2f; ++strong_hits[kEs]; }
            else if (in_list(w, kEsLight)) score[kEs] += 0.8f;
            if (in_list(w, kItStrong)) { score[kIt] += 2.2f; ++strong_hits[kIt]; }
            else if (in_list(w, kItLight)) score[kIt] += 0.8f;
            if (in_list(w, kDeStrong)) { score[kDe] += 2.2f; ++strong_hits[kDe]; }
            else if (in_list(w, kDeLight)) score[kDe] += 0.7f;
            if (in_list(w, kPlStrong)) { score[kPl] += 2.4f; ++strong_hits[kPl]; }
            else if (in_list(w, kPlLight)) score[kPl] += 0.7f;
            if (in_list(w, kPtStrong)) { score[kPt] += 2.2f; ++strong_hits[kPt]; }
            else if (in_list(w, kPtLight)) score[kPt] += 0.8f;
        }

        // Unmistakable single-word greetings/thanks when no English words are present
        if (words.size() == 1 && score[kEn] < 0.1f) {
            const std::string & w0 = words[0];
            if (w0 == "bonjour" || w0 == "bonsoir" || w0 == "merci" || w0 == "salut") return "fr";
            if (w0 == "hola" || w0 == "gracias" || w0 == "adios") return "es";
            if (w0 == "ciao" || w0 == "grazie" || w0 == "buongiorno" || w0 == "buonasera") return "it";
            if (w0 == "hallo" || w0 == "danke" || w0 == "tschuss" || w0 == "bitte") return "de";
            if (w0 == "czesc" || w0 == "dziekuje" || w0 == "prosze") return "pl";
            if (w0 == "obrigado" || w0 == "obrigada" || w0 == "ola") return "pt";
        }

        if (words.size() < 2 && !has_unique_non_en_char) {
            return fb;
        }

        int best_idx = kEn;
        float best_non_en = 0.0f;
        float second_non_en = 0.0f;
        for (int k = 1; k < kN; ++k) {
            if (score[k] > best_non_en) {
                second_non_en = best_non_en;
                best_non_en   = score[k];
                best_idx      = k;
            } else if (score[k] > second_non_en) {
                second_non_en = score[k];
            }
        }

        // Strict margin over English + require at least 1 strong word or unique diacritic/elision
        // so repeated English homographs in light lists ("to", "do", "no") never false-trigger Polish/Romance.
        if (best_idx != kEn &&
            best_non_en >= 3.2f &&
            (strong_hits[best_idx] >= 1 || has_unique_non_en_char || (best_idx == kFr && fr_elisions >= 2)) &&
            best_non_en > score[kEn] * 1.45f + 1.5f &&
            (best_non_en >= second_non_en + 0.4f || has_unique_non_en_char)) {
            return kCodes[best_idx];
        }
        return fb;
    }

    static float mood_speed_scale(const std::string & mood) {
        const std::string m = to_lower_ascii(mood);
        if (m == "manic" || m == "playful" || m == "cheerful") return 1.04f;
        if (m == "dark" || m == "menacing" || m == "dramatic") return 0.95f;
        return 1.00f;
    }

    static float expressive_speed_scale(
        const std::string & expr,
        const std::string & mood,
        bool                used_dedicated_mood) {
        const std::string e = normalize_expressiveness(expr);
        if (e == "steady") return 1.00f;
        const std::string m = to_lower_ascii(mood);
        if (e == "expressive") {
            if (m == "manic" || m == "playful" || m == "cheerful") {
                return used_dedicated_mood ? 1.04f : 1.07f;
            }
            if (m == "dark" || m == "menacing" || m == "dramatic") {
                return used_dedicated_mood ? 0.96f : 0.93f;
            }
            return 1.00f;
        }
        return used_dedicated_mood ? 1.00f : mood_speed_scale(mood);
    }

    static float expressive_position_temperature(
        const std::string & expr,
        const std::string & mood,
        float               base_pos_temp) {
        const std::string e = normalize_expressiveness(expr);
        if (e == "steady") return 3.5f;
        if (e == "expressive") {
            const std::string m = to_lower_ascii(mood);
            if (m == "manic" || m == "playful" || m == "cheerful") return 6.2f;
            return 5.6f;
        }
        return base_pos_temp;
    }

    static SplitVoiceName split_voice_name(const std::string & requested) {
        SplitVoiceName out;
        std::string cur = requested;
        static const char * const kPresets[] = {"_studio", "_fast", "_brisk", "_mild"};
        for (const char * suf : kPresets) {
            const size_t slen = std::char_traits<char>::length(suf);
            if (cur.size() > slen && cur.compare(cur.size() - slen, slen, suf) == 0) {
                out.preset_suffix = suf;
                cur.resize(cur.size() - slen);
                break;
            }
        }
        const size_t sep = cur.find("__");
        if (sep != std::string::npos && sep > 0 && sep + 2 < cur.size()) {
            out.root_base     = cur.substr(0, sep);
            out.explicit_mood = cur.substr(sep + 2);
        } else {
            out.root_base = cur;
        }
        return out;
    }

    static bool is_mood_subprofile_name(const std::string & name) {
        const auto sp = split_voice_name(name);
        return !sp.explicit_mood.empty();
    }

    static bool matches_explicit_mood(const std::string & voice_key, const std::string & mood) {
        const std::string m = to_lower_ascii(trim(mood));
        if (m.empty() || is_reset_mood(m)) return false;
        const auto sp = split_voice_name(voice_key);
        return !sp.explicit_mood.empty() && to_lower_ascii(sp.explicit_mood) == m;
    }

    // Build candidate voice lookup keys for a requested voice + desired mood.
    static std::vector<std::string> candidate_voice_keys(
        const std::string & requested,
        const std::string & mood) {
        std::vector<std::string> keys;
        const auto sp = split_voice_name(requested);
        const std::string m = to_lower_ascii(trim(mood));
        if (!m.empty() && !is_reset_mood(m) && !sp.root_base.empty()) {
            if (!sp.preset_suffix.empty()) {
                keys.push_back(sp.root_base + "__" + m + sp.preset_suffix);
            }
            keys.push_back(sp.root_base + "__" + m);
        }
        if (!requested.empty()) {
            keys.push_back(requested);
        }
        if (!sp.root_base.empty() && !sp.explicit_mood.empty()) {
            if (!sp.preset_suffix.empty()) keys.push_back(sp.root_base + sp.preset_suffix);
            keys.push_back(sp.root_base);
        }
        return keys;
    }

    static VoiceDirectiveParseResult parse_segments(
        const std::string & text,
        const std::string & initial_mood = "",
        const std::string & initial_expr = "",
        const std::string & initial_lang = "",
        const std::string & initial_inst = "") {
        VoiceDirectiveParseResult res;
        std::string cur_mood = to_lower_ascii(trim(initial_mood));
        if (is_reset_mood(cur_mood)) cur_mood.clear();
        std::string cur_expr = normalize_expressiveness(initial_expr);
        std::string cur_lang = normalize_tts_language(initial_lang);
        std::string cur_inst = trim(initial_inst);

        std::string buf;
        auto flush_buf = [&]() {
            std::string t = trim(buf);
            buf.clear();
            if (!t.empty()) {
                VoiceSegment seg;
                seg.kind           = VoiceSegment::Kind::Text;
                seg.text           = std::move(t);
                seg.mood           = cur_mood;
                seg.expressiveness = cur_expr;
                seg.language       = cur_lang;
                seg.instruct       = cur_inst;
                res.segments.push_back(std::move(seg));
            }
        };

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            if (text[i] == '[') {
                const size_t close = text.find(']', i + 1);
                // Do not intercept PronunciationLexicon inline overrides: [word](...)
                if (close != std::string::npos && close > i + 1 && close - i <= 96 &&
                    (close + 1 >= n || text[close + 1] != '(')) {
                    const std::string raw_inner = trim(text.substr(i + 1, close - i - 1));
                    const std::string low = to_lower_ascii(raw_inner);
                    bool matched = false;

                    if (low.rfind("mood:", 0) == 0) {
                        const std::string m = trim(low.substr(5));
                        if (is_valid_token(m)) {
                            flush_buf();
                            cur_mood = is_reset_mood(m) ? std::string{} : m;
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("expr:", 0) == 0 || low.rfind("express:", 0) == 0) {
                        const size_t colon = low.find(':');
                        const std::string e = normalize_expressiveness(low.substr(colon + 1));
                        if (!e.empty()) {
                            flush_buf();
                            cur_expr = e;
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("lang:", 0) == 0 || low.rfind("language:", 0) == 0) {
                        const size_t colon = low.find(':');
                        const std::string raw_l = trim(low.substr(colon + 1));
                        const std::string norm_l = normalize_tts_language(raw_l);
                        if (!norm_l.empty() || is_reset_language(raw_l)) {
                            flush_buf();
                            cur_lang = norm_l; // empty resets to auto-detect / voice default
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low.rfind("instruct:", 0) == 0) {
                        const std::string inst_val = trim(raw_inner.substr(9));
                        const std::string inst_low = to_lower_ascii(inst_val);
                        flush_buf();
                        cur_inst = (inst_low.empty() || inst_low == "none" || inst_low == "reset" || inst_low == "default")
                                       ? std::string{}
                                       : inst_val;
                        res.had_directives = true;
                        matched = true;
                    } else if (low.rfind("cue:", 0) == 0) {
                        const std::string c = canonical_cue_name(low.substr(4));
                        if (is_valid_token(c)) {
                            flush_buf();
                            VoiceSegment seg;
                            seg.kind           = VoiceSegment::Kind::Cue;
                            seg.text           = c;
                            seg.mood           = cur_mood;
                            seg.expressiveness = cur_expr;
                            res.segments.push_back(std::move(seg));
                            res.had_directives = true;
                            matched = true;
                        }
                    } else if (low == "pause" || low.rfind("pause:", 0) == 0) {
                        int ms = 250;
                        if (low.size() > 6) {
                            const std::string num = trim(low.substr(6));
                            bool all_dig = !num.empty();
                            for (char ch : num) {
                                if (!std::isdigit(static_cast<unsigned char>(ch))) { all_dig = false; break; }
                            }
                            if (all_dig) ms = std::clamp(std::atoi(num.c_str()), 50, 1500);
                        }
                        flush_buf();
                        VoiceSegment seg;
                        seg.kind           = VoiceSegment::Kind::Pause;
                        seg.mood           = cur_mood;
                        seg.expressiveness = cur_expr;
                        seg.pause_ms       = ms;
                        res.segments.push_back(std::move(seg));
                        res.had_directives = true;
                        matched = true;
                    } else {
                        const std::string canon_cue = canonical_cue_name(low);
                        if (is_known_shorthand_cue(canon_cue)) {
                            flush_buf();
                            VoiceSegment seg;
                            seg.kind           = VoiceSegment::Kind::Cue;
                            seg.text           = canon_cue;
                            seg.mood           = cur_mood;
                            seg.expressiveness = cur_expr;
                            res.segments.push_back(std::move(seg));
                            res.had_directives = true;
                            matched = true;
                        } else if (is_known_shorthand_mood(low)) {
                            flush_buf();
                            cur_mood = is_reset_mood(low) ? std::string{} : low;
                            res.had_directives = true;
                            matched = true;
                        }
                    }

                    if (matched) {
                        i = close + 1;
                        continue;
                    }
                }
            }
            buf.push_back(text[i]);
            ++i;
        }
        flush_buf();
        res.final_mood           = cur_mood;
        res.final_expressiveness = cur_expr;
        res.final_language       = cur_lang;
        res.final_instruct       = cur_inst;
        return res;
    }

    static bool is_breeze_parenthetical_cue(const std::string & raw) {
        const std::string c = to_lower_ascii(trim(raw));
        return c == "laugh" || c == "laughs" || c == "laughter" ||
               c == "chuckle" || c == "chuckles" ||
               c == "sigh" || c == "sighs" ||
               c == "clears throat" || c == "clear throat" ||
               c == "gasp" || c == "gasps" ||
               c == "snicker" || c == "snickers" ||
               c == "cough" || c == "coughs" ||
               c == "giggle" || c == "giggles";
    }

    // Strip Breeze-TTS-2 parenthetical vocal cues (e.g. "(clears throat)", "(chuckle)") on non-Breeze
    // engines (Reverb-TTS, OmniVoice, Kale, Kokoro, Qwen3-TTS) so stage directions are never spoken
    // aloud. Preserves PronunciationLexicon inline [word](...) syntax and ordinary parenthetical prose.
    static std::string strip_breeze_parenthetical_cues(const std::string & text) {
        if (text.find('(') == std::string::npos) return text;
        std::string out;
        out.reserve(text.size());
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            if (text[i] == '(' && (i == 0 || text[i - 1] != ']')) {
                const size_t close = text.find(')', i + 1);
                if (close != std::string::npos && close > i + 1 && close - i <= 32) {
                    const std::string inner = text.substr(i + 1, close - i - 1);
                    if (is_breeze_parenthetical_cue(inner)) {
                        // Collapse any redundant space around the removed stage cue cleanly
                        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) {
                            out.pop_back();
                        }
                        i = close + 1;
                        while (i < n && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
                        if (!out.empty() && i < n) {
                            const char nxt = text[i];
                            if (nxt != '.' && nxt != ',' && nxt != '!' && nxt != '?' && nxt != ';' && nxt != ':') {
                                out.push_back(' ');
                            }
                        }
                        continue;
                    }
                }
            }
            out.push_back(text[i++]);
        }
        return trim(out);
    }

    static std::string strip_directives(const std::string & text) {
        const auto parsed = parse_segments(text);
        if (!parsed.had_directives) return text;
        std::string out;
        for (const auto & seg : parsed.segments) {
            if (seg.kind != VoiceSegment::Kind::Text || seg.text.empty()) continue;
            if (!out.empty()) out.push_back(' ');
            out += seg.text;
        }
        return out;
    }
};

// Lightweight in-memory library of 24 kHz studio-leveled nonverbal audio cues per voice.
// Layout: <cues_dir>/<voice_base>/<cue_name>[_<n>].wav  (e.g. cues/joker/chuckle_1.wav).
class VoiceCueLibrary {
public:
    struct CueBank {
        std::vector<std::vector<float>> takes;
        std::vector<size_t>             bag;
        size_t                          bag_pos  = 0;
        size_t                          last_idx = static_cast<size_t>(-1);
        std::mt19937_64                 rng;
        bool                            seeded   = false;
    };

    static std::string normalize_cue_stem(const std::string & stem) {
        std::string s = VoiceDirectives::to_lower_ascii(stem);
        // Strip trailing _<digits> or -<digits> variant suffix (e.g. chuckle_1 -> chuckle)
        size_t pos = s.size();
        while (pos > 0 && std::isdigit(static_cast<unsigned char>(s[pos - 1]))) --pos;
        if (pos < s.size() && pos > 1 && (s[pos - 1] == '_' || s[pos - 1] == '-')) {
            s.resize(pos - 1);
        }
        return VoiceDirectives::canonical_cue_name(s);
    }

    size_t load_dir(const std::string & dir, uint32_t target_sr = 24000) {
        std::error_code ec;
        if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return 0;
        size_t loaded = 0;
        std::vector<std::filesystem::path> entries;
        for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
            entries.push_back(e.path());
        }
        std::sort(entries.begin(), entries.end());

        auto load_wav_into = [&](const std::string & vbase, const std::filesystem::path & wav_path) {
            const std::string ext = VoiceDirectives::to_lower_ascii(wav_path.extension().string());
            if (ext != ".wav" && ext != ".flac" && ext != ".mp3" && ext != ".ogg") return;
            std::vector<float> audio;
            uint32_t sr = 0;
            if (!io::read_audio_file(wav_path.string(), audio, sr) || audio.empty() || sr == 0) {
                std::fprintf(stderr, "[Cues] Warning: failed to read cue audio %s\n", wav_path.string().c_str());
                return;
            }
            if (sr != target_sr) {
                audio = HiggsCodecEncoder::resample_sinc(audio, static_cast<int>(sr), static_cast<int>(target_sr), true);
            }
            const std::string cue_key = normalize_cue_stem(wav_path.stem().string());
            if (cue_key.empty()) return;
            const bool is_breathy = (cue_key == "sigh" || cue_key == "gasp");
            dsp::StudioFxChain::trim_edge_silence(audio, static_cast<float>(target_sr), 0.005f, 12.0f, 30.0f);
            // Match cue tonal curve (HPF + warmth + de-mud + de-harsh) to _studio TTS speech so
            // leading cues share the exact same acoustic signature as synthesized speech.
            dsp::StudioFxConfig fx_cfg;
            fx_cfg.sample_rate_hz = static_cast<float>(target_sr);
            dsp::StudioFxChain fx(fx_cfg);
            fx.process_inplace(audio);
            // Keep cues naturally 2.5-6 dB below full speech RMS and cap makeup gain at +6 dB
            // so quiet takes never get their background noise floor boosted.
            const float target_rms = is_breathy ? 0.052f : 0.078f;
            dsp::StudioFxChain::level_speech_rms(audio, target_rms, 6.0f, -10.0f, 0.80f);
            dsp::StudioFxChain::apply_edge_fades(
                audio, static_cast<float>(target_sr),
                is_breathy ? 14.0f : 10.0f,
                is_breathy ? 28.0f : 24.0f);
            banks_[vbase][cue_key].takes.push_back(std::move(audio));
            ++loaded;
        };

        for (const auto & p : entries) {
            if (std::filesystem::is_directory(p, ec)) {
                const std::string vbase = VoiceDirectives::to_lower_ascii(p.filename().string());
                std::vector<std::filesystem::path> files;
                for (const auto & f : std::filesystem::directory_iterator(p, ec)) {
                    if (f.is_regular_file(ec)) files.push_back(f.path());
                }
                std::sort(files.begin(), files.end());
                for (const auto & f : files) load_wav_into(vbase, f);
            } else if (std::filesystem::is_regular_file(p, ec)) {
                load_wav_into("*", p);
            }
        }
        return loaded;
    }

    void add_cue(const std::string & voice_base, const std::string & cue_name, std::vector<float> samples) {
        if (samples.empty()) return;
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        banks_[vb][ck].takes.push_back(std::move(samples));
    }

    const std::vector<float> * pick_next(const std::string & voice_base, const std::string & cue_name) {
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        auto try_bank = [&](const std::string & key) -> const std::vector<float> * {
            auto vit = banks_.find(key);
            if (vit == banks_.end()) return nullptr;
            auto cit = vit->second.find(ck);
            if (cit == vit->second.end() || cit->second.takes.empty()) return nullptr;
            auto & bank = cit->second;
            const size_t n = bank.takes.size();
            if (n == 1) return &bank.takes[0];
            if (!bank.seeded) {
                const uint64_t seed =
                    static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                    (std::hash<std::string>{}(key + ":" + ck) * 0x9e3779b97f4a7c15ULL);
                bank.rng.seed(seed);
                bank.seeded = true;
            }
            if (bank.bag.size() != n || bank.bag_pos >= n) {
                bank.bag.resize(n);
                std::iota(bank.bag.begin(), bank.bag.end(), size_t{0});
                std::shuffle(bank.bag.begin(), bank.bag.end(), bank.rng);
                // Guarantee no back-to-back repeat across bag refills when >= 2 takes exist.
                if (bank.last_idx < n && bank.bag.front() == bank.last_idx) {
                    std::swap(bank.bag[0], bank.bag[1]);
                }
                bank.bag_pos = 0;
            }
            const size_t idx = bank.bag[bank.bag_pos++];
            bank.last_idx = idx;
            return &bank.takes[idx];
        };
        if (const auto * hit = try_bank(vb)) return hit;
        return try_bank("*");
    }

    bool has_cue(const std::string & voice_base, const std::string & cue_name) const {
        const std::string vb = VoiceDirectives::to_lower_ascii(voice_base);
        const std::string ck = VoiceDirectives::canonical_cue_name(cue_name);
        auto check = [&](const std::string & key) -> bool {
            auto vit = banks_.find(key);
            if (vit == banks_.end()) return false;
            auto cit = vit->second.find(ck);
            return cit != vit->second.end() && !cit->second.takes.empty();
        };
        return check(vb) || check("*");
    }

    size_t total_cues() const noexcept {
        size_t n = 0;
        for (const auto & [vb, m] : banks_) {
            for (const auto & [ck, b] : m) n += b.takes.size();
        }
        return n;
    }

    std::vector<std::string> cues_for(const std::string & voice_base) const {
        std::vector<std::string> out;
        auto vit = banks_.find(VoiceDirectives::to_lower_ascii(voice_base));
        if (vit == banks_.end()) return out;
        for (const auto & [ck, b] : vit->second) {
            if (!b.takes.empty()) out.push_back(ck);
        }
        return out;
    }

    std::string summary_json() const {
        std::ostringstream js;
        js << "{";
        bool first_v = true;
        for (const auto & [vb, m] : banks_) {
            if (!first_v) js << ",";
            first_v = false;
            js << "\"" << vb << "\":[";
            bool first_c = true;
            for (const auto & [ck, b] : m) {
                if (b.takes.empty()) continue;
                if (!first_c) js << ",";
                first_c = false;
                js << "\"" << ck << "\"";
            }
            js << "]";
        }
        js << "}";
        return js.str();
    }

private:
    std::map<std::string, std::map<std::string, CueBank>> banks_;
};

} // namespace llama_voice
