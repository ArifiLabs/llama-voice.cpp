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
    int         pause_ms = 0;
};

struct VoiceDirectiveParseResult {
    std::vector<VoiceSegment> segments;
    std::string               final_mood;
    std::string               final_expressiveness;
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
            "dry", "smug", "manic", "dark", "calm", "warm",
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
        const std::string & initial_expr = "") {
        VoiceDirectiveParseResult res;
        std::string cur_mood = to_lower_ascii(trim(initial_mood));
        if (is_reset_mood(cur_mood)) cur_mood.clear();
        std::string cur_expr = normalize_expressiveness(initial_expr);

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
                res.segments.push_back(std::move(seg));
            }
        };

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            if (text[i] == '[') {
                const size_t close = text.find(']', i + 1);
                // Do not intercept PronunciationLexicon inline overrides: [word](...)
                if (close != std::string::npos && close > i + 1 && close - i <= 40 &&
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
        return res;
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
