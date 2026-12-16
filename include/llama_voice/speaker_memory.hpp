#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace llama_voice {

struct SpeakerMemoryFact {
    std::string id;
    std::string text;
    std::string category     = "general";
    int64_t     created_ms   = 0;
    float       source_score = 1.0f;
};

struct SpeakerMemoryEpisode {
    int64_t     ts_ms = 0;
    std::string room;
    std::string text;
    float       score = 1.0f;
};

struct SpeakerMemoryProfile {
    std::string                       speaker;
    std::vector<SpeakerMemoryFact>    facts;
    std::vector<SpeakerMemoryEpisode> episodes;
};

struct SpeakerMemorySummary {
    std::string speaker;
    size_t      fact_count    = 0;
    size_t      episode_count = 0;
    int64_t     last_ts_ms    = 0;
};

struct SpeakerMemoryWriteGate {
    std::string speaker;
    float       score               = 0.0f;
    float       min_score           = 0.42f;
    float       margin              = 1.0f;
    float       min_margin          = 0.08f;
    bool        explicit_user_write = false; // Manual UI/REST pin bypasses voice score gate (still rejects unknown/blocked)
};

struct SpeakerMemoryWriteResult {
    bool        written        = false;
    std::string reason;        // "ok"|"empty_text"|"unmatched_speaker"|"blocked_speaker"|"ambiguous_score"|"ambiguous_margin"|"duplicate"
    std::string fact_id;
    size_t      total_facts    = 0;
    size_t      total_episodes = 0;
};

// Pure C++20 local ambiguity-gated per-speaker memory store.
// Zero external dependencies, atomic per-speaker JSON persistence (<dir>/<speaker>.memory.json),
// strict refusal on ambiguous/low-margin/self-echo voice turns, keyword+recency retrieval, and
// atomic guest_NNN -> permanent member migration on bind_guest().
class SpeakerMemoryStore {
public:
    static constexpr size_t kMaxFacts    = 64;
    static constexpr size_t kMaxEpisodes = 200;

    SpeakerMemoryStore() {
        blocked_ = {"unknown", "jarvis_self", "assistant", "system"};
    }

    void set_blocked_speakers(const std::vector<std::string> & names) {
        std::lock_guard<std::mutex> lk(mu_);
        blocked_.clear();
        blocked_.insert("unknown");
        for (const auto & n : names) {
            const std::string lo = to_lower_ascii(n);
            if (!lo.empty()) blocked_.insert(lo);
        }
    }

    bool is_blocked(const std::string & speaker) const {
        std::lock_guard<std::mutex> lk(mu_);
        return is_blocked_locked(speaker);
    }

    // Set persistence directory and load any existing *.memory.json files.
    int set_storage_dir(const std::string & dir_path) {
        std::lock_guard<std::mutex> lk(mu_);
        storage_dir_ = dir_path;
        if (storage_dir_.empty()) return 0;
        return load_dir_locked(storage_dir_);
    }

    const std::string & storage_dir() const noexcept { return storage_dir_; }

    SpeakerMemoryWriteResult record_episode(
        const SpeakerMemoryWriteGate & gate,
        const std::string &            text,
        const std::string &            room  = "",
        int64_t                        ts_ms = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        SpeakerMemoryWriteResult res;
        const std::string clean = clean_text(text, 400);
        if (clean.empty()) {
            res.reason = "empty_text";
            return res;
        }
        if (!check_gate_locked(gate, res.reason)) return res;

        const std::string key = normalize_key(gate.speaker);
        auto & prof = profiles_[key];
        if (prof.speaker.empty()) prof.speaker = gate.speaker;

        const int64_t ts = (ts_ms > 0) ? ts_ms : now_epoch_ms();
        if (!prof.episodes.empty()) {
            const auto & last = prof.episodes.back();
            if (last.text == clean && std::llabs(ts - last.ts_ms) < 10000LL) {
                res.reason         = "duplicate";
                res.total_facts    = prof.facts.size();
                res.total_episodes = prof.episodes.size();
                return res;
            }
        }
        while (prof.episodes.size() >= kMaxEpisodes) {
            prof.episodes.erase(prof.episodes.begin());
        }
        prof.episodes.push_back(SpeakerMemoryEpisode{ts, clean_text(room, 64), clean, gate.score});
        save_profile_locked(prof);
        res.written        = true;
        res.reason         = "ok";
        res.total_facts    = prof.facts.size();
        res.total_episodes = prof.episodes.size();
        return res;
    }

    SpeakerMemoryWriteResult add_fact(
        const SpeakerMemoryWriteGate & gate,
        const std::string &            text,
        const std::string &            category = "general",
        int64_t                        ts_ms    = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        SpeakerMemoryWriteResult res;
        const std::string clean = clean_text(text, 240);
        if (clean.empty()) {
            res.reason = "empty_text";
            return res;
        }
        if (!check_gate_locked(gate, res.reason)) return res;

        const std::string key = normalize_key(gate.speaker);
        auto & prof = profiles_[key];
        if (prof.speaker.empty()) prof.speaker = gate.speaker;

        const std::string clean_lo = to_lower_ascii(clean);
        for (const auto & f : prof.facts) {
            if (to_lower_ascii(f.text) == clean_lo) {
                res.reason         = "duplicate";
                res.fact_id        = f.id;
                res.total_facts    = prof.facts.size();
                res.total_episodes = prof.episodes.size();
                return res;
            }
        }
        while (prof.facts.size() >= kMaxFacts) {
            prof.facts.erase(prof.facts.begin());
        }
        const int64_t ts = (ts_ms > 0) ? ts_ms : now_epoch_ms();
        char id_buf[48];
        std::snprintf(id_buf, sizeof(id_buf), "f_%llu", static_cast<unsigned long long>(++fact_seq_));
        SpeakerMemoryFact nf;
        nf.id           = id_buf;
        nf.text         = clean;
        nf.category     = category.empty() ? "general" : clean_text(category, 32);
        nf.created_ms   = ts;
        nf.source_score = gate.score;
        prof.facts.push_back(nf);
        save_profile_locked(prof);

        res.written        = true;
        res.reason         = "ok";
        res.fact_id        = nf.id;
        res.total_facts    = prof.facts.size();
        res.total_episodes = prof.episodes.size();
        return res;
    }

    bool remove_fact(const std::string & speaker, const std::string & fact_id_or_text) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = profiles_.find(normalize_key(speaker));
        if (it == profiles_.end()) return false;
        auto & facts = it->second.facts;
        const size_t before = facts.size();
        const std::string needle_lo = to_lower_ascii(fact_id_or_text);
        facts.erase(
            std::remove_if(facts.begin(), facts.end(),
                           [&](const SpeakerMemoryFact & f) {
                               return f.id == fact_id_or_text || to_lower_ascii(f.text) == needle_lo;
                           }),
            facts.end());
        if (facts.size() == before) return false;
        save_profile_locked(it->second);
        return true;
    }

    SpeakerMemoryProfile get_profile(const std::string & speaker) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = profiles_.find(normalize_key(speaker));
        if (it == profiles_.end()) {
            SpeakerMemoryProfile empty;
            empty.speaker = speaker;
            return empty;
        }
        return it->second;
    }

    std::vector<SpeakerMemorySummary> list_speakers() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<SpeakerMemorySummary> out;
        out.reserve(profiles_.size());
        for (const auto & [k, p] : profiles_) {
            int64_t last_ts = 0;
            for (const auto & f : p.facts) last_ts = std::max(last_ts, f.created_ms);
            for (const auto & e : p.episodes) last_ts = std::max(last_ts, e.ts_ms);
            out.push_back(SpeakerMemorySummary{p.speaker, p.facts.size(), p.episodes.size(), last_ts});
        }
        return out;
    }

    // Retrieve compact keyword+recency-ranked prompt snippet for injecting into a USER turn
    // (never into a static LLM system prompt, preserving KV prefix cache!).
    std::string query_context(
        const std::string & speaker,
        const std::string & display_name = "",
        const std::string & query_text   = "",
        size_t              max_facts    = 6,
        size_t              max_episodes = 4,
        size_t              max_chars    = 900) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = profiles_.find(normalize_key(speaker));
        if (it == profiles_.end()) return {};
        const auto & prof = it->second;
        if (prof.facts.empty() && prof.episodes.empty()) return {};

        const auto qtoks = tokenize(query_text);
        auto score_item = [&](const std::string & txt, size_t idx, size_t total) -> double {
            double s = (total > 1) ? (0.30 * static_cast<double>(idx) / static_cast<double>(total - 1)) : 0.30;
            if (!qtoks.empty()) {
                const auto itoks = tokenize(txt);
                int hits = 0;
                for (const auto & qt : qtoks) {
                    if (itoks.count(qt)) ++hits;
                }
                s += static_cast<double>(hits) / static_cast<double>(std::max<size_t>(1, qtoks.size()));
            }
            return s;
        };

        std::vector<std::pair<double, size_t>> f_rank;
        f_rank.reserve(prof.facts.size());
        for (size_t i = 0; i < prof.facts.size(); ++i) {
            f_rank.emplace_back(score_item(prof.facts[i].text, i, prof.facts.size()), i);
        }
        std::stable_sort(f_rank.begin(), f_rank.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });

        std::vector<std::pair<double, size_t>> e_rank;
        e_rank.reserve(prof.episodes.size());
        for (size_t i = 0; i < prof.episodes.size(); ++i) {
            e_rank.emplace_back(score_item(prof.episodes[i].text, i, prof.episodes.size()), i);
        }
        std::stable_sort(e_rank.begin(), e_rank.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });

        const std::string label = display_name.empty() ? prof.speaker : display_name;
        std::string out = "[Speaker Memory (" + label + "):";
        bool added_any = false;
        const size_t nf = std::min(max_facts, f_rank.size());
        if (nf > 0) {
            out += " Facts: ";
            for (size_t i = 0; i < nf; ++i) {
                const auto & f = prof.facts[f_rank[i].second];
                std::string piece = (i ? "; " : "") + f.text;
                if (out.size() + piece.size() + 2 > max_chars) break;
                out += piece;
                added_any = true;
            }
        }
        const size_t ne = std::min(max_episodes, e_rank.size());
        if (ne > 0 && out.size() + 24 < max_chars) {
            out += (added_any ? " | Recent: " : " Recent: ");
            for (size_t i = 0; i < ne; ++i) {
                const auto & e = prof.episodes[e_rank[i].second];
                std::string piece = (i ? "; " : "") + clean_text(e.text, 120);
                if (out.size() + piece.size() + 2 > max_chars) break;
                out += piece;
                added_any = true;
            }
        }
        out += "]";
        return added_any ? out : std::string{};
    }

    // Atomically migrate all memories from guest_NNN (or old speaker name) into target speaker.
    bool migrate_speaker(const std::string & from_speaker, const std::string & to_speaker) {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string fk = normalize_key(from_speaker);
        const std::string tk = normalize_key(to_speaker);
        if (fk.empty() || tk.empty() || fk == tk) return false;
        auto fit = profiles_.find(fk);
        if (fit == profiles_.end()) return false;

        auto & dst = profiles_[tk];
        if (dst.speaker.empty()) dst.speaker = to_speaker;

        std::set<std::string> seen_facts;
        for (const auto & f : dst.facts) seen_facts.insert(to_lower_ascii(f.text));
        for (const auto & f : fit->second.facts) {
            const std::string lo = to_lower_ascii(f.text);
            if (!seen_facts.count(lo)) {
                if (dst.facts.size() >= kMaxFacts) dst.facts.erase(dst.facts.begin());
                dst.facts.push_back(f);
                seen_facts.insert(lo);
            }
        }

        dst.episodes.insert(dst.episodes.end(), fit->second.episodes.begin(), fit->second.episodes.end());
        std::stable_sort(dst.episodes.begin(), dst.episodes.end(),
                         [](const SpeakerMemoryEpisode & a, const SpeakerMemoryEpisode & b) {
                             return a.ts_ms < b.ts_ms;
                         });
        if (dst.episodes.size() > kMaxEpisodes) {
            dst.episodes.erase(dst.episodes.begin(),
                               dst.episodes.begin() + static_cast<ptrdiff_t>(dst.episodes.size() - kMaxEpisodes));
        }

        const std::string old_name = fit->second.speaker;
        profiles_.erase(fit);
        save_profile_locked(dst);
        remove_file_locked(old_name);
        return true;
    }

    bool clear_speaker(const std::string & speaker) {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string k = normalize_key(speaker);
        auto it = profiles_.find(k);
        const std::string fname = (it != profiles_.end()) ? it->second.speaker : speaker;
        const bool existed = (it != profiles_.end());
        if (existed) profiles_.erase(it);
        remove_file_locked(fname);
        return existed;
    }

private:
    mutable std::mutex                         mu_;
    std::string                                storage_dir_;
    std::set<std::string>                      blocked_;
    std::map<std::string, SpeakerMemoryProfile> profiles_;
    uint64_t                                   fact_seq_ = 0;

    static std::string to_lower_ascii(const std::string & s) {
        std::string out;
        out.reserve(s.size());
        for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
        return out;
    }

    static std::string normalize_key(const std::string & s) {
        std::string out;
        for (unsigned char c : s) {
            if (std::isalnum(c) || c == '-' || c == '_') out.push_back(static_cast<char>(std::tolower(c)));
            else if (c == ' ') out.push_back('_');
        }
        return out;
    }

    static std::string clean_text(const std::string & in, size_t max_len) {
        std::string out;
        out.reserve(std::min(in.size(), max_len));
        bool prev_sp = true;
        for (unsigned char c : in) {
            if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
                if (!prev_sp && out.size() < max_len) {
                    out.push_back(' ');
                    prev_sp = true;
                }
            } else if (c >= 0x20) {
                if (out.size() >= max_len) break;
                out.push_back(static_cast<char>(c));
                prev_sp = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }

    static int64_t now_epoch_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    static std::set<std::string> tokenize(const std::string & s) {
        std::set<std::string> toks;
        std::string cur;
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                cur.push_back(static_cast<char>(std::tolower(c)));
            } else if (!cur.empty()) {
                if (cur.size() >= 3) toks.insert(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 3) toks.insert(cur);
        return toks;
    }

    static std::string json_escape(const std::string & s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) out.push_back(' ');
                    else out.push_back(static_cast<char>(c));
                    break;
            }
        }
        return out;
    }

    static bool extract_str(const std::string & json, const std::string & key, std::string & out) {
        const std::string pat = "\"" + key + "\"";
        const size_t kpos = json.find(pat);
        if (kpos == std::string::npos) return false;
        const size_t cpos = json.find(':', kpos + pat.size());
        if (cpos == std::string::npos) return false;
        size_t i = cpos + 1;
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
        if (i >= json.size() || json[i] != '"') return false;
        ++i;
        std::string res;
        while (i < json.size()) {
            const char ch = json[i++];
            if (ch == '"') { out = std::move(res); return true; }
            if (ch == '\\' && i < json.size()) {
                const char e = json[i++];
                switch (e) {
                    case '"':  res.push_back('"');  break;
                    case '\\': res.push_back('\\'); break;
                    case '/':  res.push_back('/');  break;
                    case 'n':  res.push_back('\n'); break;
                    case 'r':  res.push_back('\r'); break;
                    case 't':  res.push_back('\t'); break;
                    default:   res.push_back(e);    break;
                }
            } else {
                res.push_back(ch);
            }
        }
        return false;
    }

    static bool extract_i64(const std::string & json, const std::string & key, int64_t & out) {
        const std::string pat = "\"" + key + "\"";
        const size_t kpos = json.find(pat);
        if (kpos == std::string::npos) return false;
        const size_t cpos = json.find(':', kpos + pat.size());
        if (cpos == std::string::npos) return false;
        size_t i = cpos + 1;
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
        if (i >= json.size()) return false;
        char * endp = nullptr;
        const long long v = std::strtoll(json.c_str() + i, &endp, 10);
        if (endp == json.c_str() + i) return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    static bool extract_f32(const std::string & json, const std::string & key, float & out) {
        const std::string pat = "\"" + key + "\"";
        const size_t kpos = json.find(pat);
        if (kpos == std::string::npos) return false;
        const size_t cpos = json.find(':', kpos + pat.size());
        if (cpos == std::string::npos) return false;
        size_t i = cpos + 1;
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
        if (i >= json.size()) return false;
        char * endp = nullptr;
        const float v = std::strtof(json.c_str() + i, &endp);
        if (endp == json.c_str() + i) return false;
        out = v;
        return true;
    }

    static std::vector<std::string> extract_object_array(const std::string & json, const std::string & key) {
        std::vector<std::string> objs;
        const std::string pat = "\"" + key + "\"";
        const size_t kpos = json.find(pat);
        if (kpos == std::string::npos) return objs;
        const size_t arr_open = json.find('[', kpos + pat.size());
        if (arr_open == std::string::npos) return objs;
        int depth = 0;
        bool in_str = false, esc = false;
        size_t obj_beg = std::string::npos;
        int obj_depth = 0;
        for (size_t i = arr_open; i < json.size(); ++i) {
            const char ch = json[i];
            if (in_str) {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') in_str = false;
                continue;
            }
            if (ch == '"') { in_str = true; continue; }
            if (ch == '[') { ++depth; continue; }
            if (ch == ']') {
                --depth;
                if (depth == 0) break;
                continue;
            }
            if (depth == 1 && ch == '{') {
                if (obj_depth == 0) obj_beg = i;
                ++obj_depth;
            } else if (depth == 1 && ch == '}' && obj_depth > 0) {
                --obj_depth;
                if (obj_depth == 0 && obj_beg != std::string::npos) {
                    objs.push_back(json.substr(obj_beg, i - obj_beg + 1));
                    obj_beg = std::string::npos;
                }
            }
        }
        return objs;
    }

    bool is_blocked_locked(const std::string & speaker) const {
        const std::string lo = to_lower_ascii(speaker);
        if (lo.empty()) return true;
        return blocked_.count(lo) > 0;
    }

    bool check_gate_locked(const SpeakerMemoryWriteGate & gate, std::string & out_reason) const {
        if (gate.speaker.empty() || to_lower_ascii(gate.speaker) == "unknown") {
            out_reason = "unmatched_speaker";
            return false;
        }
        if (is_blocked_locked(gate.speaker)) {
            out_reason = "blocked_speaker";
            return false;
        }
        if (!gate.explicit_user_write) {
            if (gate.score < gate.min_score) {
                out_reason = "ambiguous_score";
                return false;
            }
            if (gate.margin < gate.min_margin) {
                out_reason = "ambiguous_margin";
                return false;
            }
        }
        return true;
    }

    void save_profile_locked(const SpeakerMemoryProfile & p) const {
        if (storage_dir_.empty()) return;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(storage_dir_, ec);
        if (ec) return;
        const std::string fn = normalize_key(p.speaker);
        if (fn.empty()) return;
        const fs::path fpath = fs::path(storage_dir_) / (fn + ".memory.json");
        const fs::path tmp   = fs::path(fpath.string() + ".tmp");
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        ofs << std::setprecision(6);
        ofs << "{\n  \"format\": \"llama-voice-speaker-memory-v1\",\n";
        ofs << "  \"speaker\": \"" << json_escape(p.speaker) << "\",\n";
        ofs << "  \"facts\": [\n";
        for (size_t i = 0; i < p.facts.size(); ++i) {
            const auto & f = p.facts[i];
            ofs << "    {\"id\":\"" << json_escape(f.id)
                << "\",\"category\":\"" << json_escape(f.category)
                << "\",\"created_ms\":" << f.created_ms
                << ",\"source_score\":" << f.source_score
                << ",\"text\":\"" << json_escape(f.text) << "\"}"
                << (i + 1 < p.facts.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n  \"episodes\": [\n";
        for (size_t i = 0; i < p.episodes.size(); ++i) {
            const auto & e = p.episodes[i];
            ofs << "    {\"ts_ms\":" << e.ts_ms
                << ",\"room\":\"" << json_escape(e.room)
                << "\",\"score\":" << e.score
                << ",\"text\":\"" << json_escape(e.text) << "\"}"
                << (i + 1 < p.episodes.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        ofs.close();
        if (!ofs) return;
        fs::rename(tmp, fpath, ec);
        if (ec) {
            fs::remove(fpath, ec);
            ec.clear();
            fs::rename(tmp, fpath, ec);
        }
    }

    void remove_file_locked(const std::string & speaker) const {
        if (storage_dir_.empty()) return;
        const std::string fn = normalize_key(speaker);
        if (fn.empty()) return;
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(storage_dir_) / (fn + ".memory.json"), ec);
    }

    int load_dir_locked(const std::string & dir_path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) return 0;
        int loaded = 0;
        for (const auto & entry : fs::directory_iterator(dir_path, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.size() <= 12 || fname.compare(fname.size() - 12, 12, ".memory.json") != 0) continue;
            std::ifstream ifs(entry.path());
            if (!ifs) continue;
            std::ostringstream ss;
            ss << ifs.rdbuf();
            const std::string txt = ss.str();

            SpeakerMemoryProfile p;
            if (!extract_str(txt, "speaker", p.speaker) || p.speaker.empty()) continue;
            for (const auto & fo : extract_object_array(txt, "facts")) {
                SpeakerMemoryFact f;
                (void) extract_str(fo, "id", f.id);
                (void) extract_str(fo, "category", f.category);
                (void) extract_str(fo, "text", f.text);
                (void) extract_i64(fo, "created_ms", f.created_ms);
                (void) extract_f32(fo, "source_score", f.source_score);
                if (!f.text.empty()) {
                    if (f.id.rfind("f_", 0) == 0) {
                        const unsigned long long n = std::strtoull(f.id.c_str() + 2, nullptr, 10);
                        if (n > fact_seq_) fact_seq_ = static_cast<uint64_t>(n);
                    }
                    p.facts.push_back(std::move(f));
                }
            }
            for (const auto & eo : extract_object_array(txt, "episodes")) {
                SpeakerMemoryEpisode e;
                (void) extract_i64(eo, "ts_ms", e.ts_ms);
                (void) extract_str(eo, "room", e.room);
                (void) extract_str(eo, "text", e.text);
                (void) extract_f32(eo, "score", e.score);
                if (!e.text.empty()) p.episodes.push_back(std::move(e));
            }
            profiles_[normalize_key(p.speaker)] = std::move(p);
            ++loaded;
        }
        return loaded;
    }
};

} // namespace llama_voice
