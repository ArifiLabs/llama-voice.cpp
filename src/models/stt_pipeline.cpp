#include "llama_voice/stt_pipeline.hpp"
#include "llama_voice/stft_blend.hpp"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace llama_voice {

namespace {

constexpr size_t   kMaxFilterPcmBytes = 60u * 16000u * 2u;
constexpr uint32_t kResetMarker       = 0xFFFFFFFFu;
constexpr uint32_t kFinishMarker      = 0u;

std::string json_escape_str(const std::string & s) {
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
                if (c >= 0x20) out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

#ifdef _WIN32
bool spawn_piped_process(const std::vector<std::string> &, int & out_pid, int & out_fd_in, int & out_fd_out) {
    out_pid = -1; out_fd_in = -1; out_fd_out = -1;
    std::fprintf(stderr, "[STT Pipeline] External POSIX pipe workers are not supported on Windows; failing open.\n");
    return false;
}
void kill_piped_process(int & pid, int & fd_in, int & fd_out) {
    pid = -1; fd_in = -1; fd_out = -1;
}
bool process_alive(int) { return false; }
bool poll_write_all(int, const void *, size_t, int) { return false; }
bool poll_read_all(int, void *, size_t, int) { return false; }
bool poll_read_line(int, std::string &, int) { return false; }
#else
bool spawn_piped_process(const std::vector<std::string> & argv, int & out_pid, int & out_fd_in, int & out_fd_out) {
    if (argv.empty()) return false;
    int p_in[2]  = {-1, -1};
    int p_out[2] = {-1, -1};
    if (::pipe(p_in) != 0) return false;
    if (::pipe(p_out) != 0) {
        ::close(p_in[0]);
        ::close(p_in[1]);
        return false;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(p_in[0]); ::close(p_in[1]);
        ::close(p_out[0]); ::close(p_out[1]);
        return false;
    }
    if (pid == 0) {
        ::dup2(p_in[0], STDIN_FILENO);
        ::dup2(p_out[1], STDOUT_FILENO);
        ::close(p_in[0]); ::close(p_in[1]);
        ::close(p_out[0]); ::close(p_out[1]);
        std::vector<char *> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto & a : argv) cargv.push_back(const_cast<char *>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }

    ::close(p_in[0]);
    ::close(p_out[1]);
    ::fcntl(p_in[1], F_SETFL, O_NONBLOCK);
    ::fcntl(p_out[0], F_SETFL, O_NONBLOCK);

    out_pid    = static_cast<int>(pid);
    out_fd_in  = p_in[1];
    out_fd_out = p_out[0];
    return true;
}

void kill_piped_process(int & pid, int & fd_in, int & fd_out) {
    if (fd_in >= 0) { ::close(fd_in); fd_in = -1; }
    if (fd_out >= 0) { ::close(fd_out); fd_out = -1; }
    if (pid > 0) {
        ::kill(static_cast<pid_t>(pid), SIGKILL);
        int st = 0;
        ::waitpid(static_cast<pid_t>(pid), &st, 0);
        pid = -1;
    }
}

bool process_alive(int pid) {
    if (pid <= 0) return false;
    int st = 0;
    const pid_t r = ::waitpid(static_cast<pid_t>(pid), &st, WNOHANG);
    return r == 0;
}

bool poll_write_all(int fd, const void * buf, size_t n, int timeout_ms) {
    const auto * p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (sent < n) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLOUT, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
        const ssize_t w = ::write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool poll_read_all(int fd, void * buf, size_t n, int timeout_ms) {
    auto * p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (got < n) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr <= 0) return false;
        const ssize_t r = ::read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool poll_read_line(int fd, std::string & line, int timeout_ms) {
    line.clear();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (line.size() < 65536) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr <= 0) return false;
        char c = 0;
        const ssize_t r = ::read(fd, &c, 1);
        if (r < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        if (c == '\n') return true;
        if (c != '\r') line.push_back(c);
    }
    return false;
}
#endif // !_WIN32

// Lightweight JSON helpers for rules & JSONL responses
bool mini_parse_string(const std::string & s, size_t & pos, std::string & out) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool mini_find_str(const std::string & src, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return false;
    ++pos;
    return mini_parse_string(src, pos, out);
}

bool mini_find_num(const std::string & src, const std::string & key, double & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size()) return false;
    char * endp = nullptr;
    out = std::strtod(src.c_str() + pos, &endp);
    return endp != src.c_str() + pos;
}

bool mini_find_bool(const std::string & src, const std::string & key, bool & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (src.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (src.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

size_t count_words(const std::string & s) {
    std::istringstream iss(s);
    std::string w;
    size_t n = 0;
    while (iss >> w) ++n;
    return n;
}

} // namespace

// ============================================================================
// StreamingAudioFilter
// ============================================================================

StreamingAudioFilter::StreamingAudioFilter(std::vector<std::string> argv, float blend_strength, int finish_timeout_ms)
    : argv_(std::move(argv)), blend_strength_(blend_strength), finish_timeout_ms_(finish_timeout_ms) {}

StreamingAudioFilter::~StreamingAudioFilter() {
    stop();
}

bool StreamingAudioFilter::write_all_timeout(int fd, const void * buf, size_t n, int timeout_ms) {
    return poll_write_all(fd, buf, n, timeout_ms);
}

bool StreamingAudioFilter::read_all_timeout(int fd, void * buf, size_t n, int timeout_ms) {
    return poll_read_all(fd, buf, n, timeout_ms);
}

void StreamingAudioFilter::kill_locked() {
    kill_piped_process(pid_, fd_in_, fd_out_);
    busy_ = false;
}

bool StreamingAudioFilter::spawn_locked() {
    kill_locked();
    if (!spawn_piped_process(argv_, pid_, fd_in_, fd_out_)) {
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(retry_cooldown_s_);
        return false;
    }
    char ready = 0;
    if (!read_all_timeout(fd_out_, &ready, 1, 15000) || ready != 'R') {
        std::fprintf(stderr, "[AudioFilter] startup failed or timed out; failing open to raw mic audio\n");
        kill_locked();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(retry_cooldown_s_);
        return false;
    }
    std::fprintf(stderr, "[AudioFilter] ready (%s, blend=%.0f%%)\n", argv_[0].c_str(), blend_strength_ * 100.0f);
    return true;
}

bool StreamingAudioFilter::start() {
    std::lock_guard<std::mutex> lk(mu_);
    return spawn_locked();
}

void StreamingAudioFilter::stop() {
    std::lock_guard<std::mutex> lk(mu_);
    kill_locked();
}

bool StreamingAudioFilter::acquire() {
    std::lock_guard<std::mutex> lk(mu_);
    if (busy_) return false;
    if (pid_ <= 0 || !process_alive(pid_)) {
        if (std::chrono::steady_clock::now() < next_retry_) return false;
        if (!spawn_locked()) return false;
    }
    if (!write_all_timeout(fd_in_, &kResetMarker, sizeof(kResetMarker), 250)) {
        kill_locked();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(retry_cooldown_s_);
        return false;
    }
    busy_ = true;
    return true;
}

bool StreamingAudioFilter::feed(std::span<const int16_t> pcm16, size_t total_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!busy_ || pid_ <= 0 || total_bytes > kMaxFilterPcmBytes) return false;
    const uint32_t len = static_cast<uint32_t>(pcm16.size() * sizeof(int16_t));
    if (len == 0) return true;
    if (!write_all_timeout(fd_in_, &len, sizeof(len), 250) ||
        !write_all_timeout(fd_in_, pcm16.data(), len, 250)) {
        std::fprintf(stderr, "[AudioFilter] feed error; failing open\n");
        kill_locked();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(retry_cooldown_s_);
        return false;
    }
    return true;
}

bool StreamingAudioFilter::finish(std::span<const int16_t> original, std::vector<int16_t> & out_pcm16) {
    std::vector<int16_t> cleaned(original.size());
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!busy_ || pid_ <= 0 || original.empty()) {
            out_pcm16.assign(original.begin(), original.end());
            return false;
        }
        const size_t nbytes = original.size() * sizeof(int16_t);
        if (!write_all_timeout(fd_in_, &kFinishMarker, sizeof(kFinishMarker), 250) ||
            !read_all_timeout(fd_out_, cleaned.data(), nbytes, finish_timeout_ms_)) {
            std::fprintf(stderr, "[AudioFilter] finish timeout/error; failing open\n");
            kill_locked();
            next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(retry_cooldown_s_);
            out_pcm16.assign(original.begin(), original.end());
            return false;
        }
    }
    out_pcm16 = dsp::phase_preserving_stft_blend(original, cleaned, blend_strength_);
    return true;
}

void StreamingAudioFilter::release() {
    std::lock_guard<std::mutex> lk(mu_);
    busy_ = false;
}

// ============================================================================
// TranscriptPostProcessor
// ============================================================================

bool TranscriptPostProcessor::load_json(const std::string & path, std::string * err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "Failed to open transcript rules JSON: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();

    rules_.clear();
    pass_keywords_.clear();

    // Parse "replace": [ { "pattern": "...", "replacement": "...", "context": "..." }, ... ]
    size_t rpos = src.find("\"replace\"");
    if (rpos != std::string::npos) {
        size_t arr_start = src.find('[', rpos);
        if (arr_start != std::string::npos) {
            size_t pos = arr_start + 1;
            while (pos < src.size()) {
                while (pos < src.size() && (std::isspace(static_cast<unsigned char>(src[pos])) || src[pos] == ',')) ++pos;
                if (pos >= src.size() || src[pos] == ']') break;
                if (src[pos] != '{') { ++pos; continue; }
                size_t obj_end = pos + 1;
                int depth = 1;
                bool in_str = false;
                while (obj_end < src.size() && depth > 0) {
                    char c = src[obj_end++];
                    if (c == '\\' && in_str && obj_end < src.size()) { ++obj_end; continue; }
                    if (c == '"') in_str = !in_str;
                    else if (!in_str && c == '{') ++depth;
                    else if (!in_str && c == '}') --depth;
                }
                const std::string obj = src.substr(pos, obj_end - pos);
                pos = obj_end;

                std::string pat, rep, ctx;
                if (mini_find_str(obj, "pattern", pat) && mini_find_str(obj, "replacement", rep)) {
                    try {
                        TranscriptRule rule;
                        rule.pattern     = std::regex(pat, std::regex::ECMAScript | std::regex::icase);
                        rule.replacement = rep;
                        if (mini_find_str(obj, "context", ctx) && !ctx.empty()) {
                            rule.has_context = true;
                            rule.context     = std::regex(ctx, std::regex::ECMAScript | std::regex::icase);
                        }
                        rules_.push_back(std::move(rule));
                    } catch (const std::regex_error & e) {
                        if (err) *err = std::string("Invalid transcript rule regex: ") + e.what();
                        return false;
                    }
                }
            }
        }
    }

    // Parse "pass_keywords": [ "regex1", "regex2", ... ]
    size_t kpos = src.find("\"pass_keywords\"");
    if (kpos != std::string::npos) {
        size_t arr_start = src.find('[', kpos);
        if (arr_start != std::string::npos) {
            size_t pos = arr_start + 1;
            while (pos < src.size()) {
                while (pos < src.size() && (std::isspace(static_cast<unsigned char>(src[pos])) || src[pos] == ',')) ++pos;
                if (pos >= src.size() || src[pos] == ']') break;
                std::string kw;
                if (!mini_parse_string(src, pos, kw)) break;
                try {
                    pass_keywords_.emplace_back(kw, std::regex::ECMAScript | std::regex::icase);
                } catch (const std::regex_error & e) {
                    if (err) *err = std::string("Invalid pass_keyword regex: ") + e.what();
                    return false;
                }
            }
        }
    }

    std::fprintf(stderr, "[TranscriptRules] loaded %zu replace rules and %zu pass keyword patterns from %s\n",
                 rules_.size(), pass_keywords_.size(), path.c_str());
    return true;
}

std::string TranscriptPostProcessor::normalize(const std::string & text) const {
    if (text.empty() || rules_.empty()) return text;
    std::string out = text;
    for (const auto & r : rules_) {
        if (r.has_context && !std::regex_search(out, r.context)) continue;
        out = std::regex_replace(out, r.pattern, r.replacement);
    }
    return out;
}

bool TranscriptPostProcessor::matches_pass_keyword(const std::string & text) const {
    for (const auto & re : pass_keywords_) {
        if (std::regex_search(text, re)) return true;
    }
    return false;
}

// ============================================================================
// ChatterGate
// ============================================================================

ChatterGate::ChatterGate(Config cfg) : cfg_(std::move(cfg)) {}

ChatterGate::~ChatterGate() {
    stop();
}

void ChatterGate::kill_locked() {
    kill_piped_process(pid_, fd_in_, fd_out_);
}

bool ChatterGate::spawn_locked() {
    kill_locked();
    if (!spawn_piped_process(cfg_.argv, pid_, fd_in_, fd_out_)) {
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        return false;
    }
    std::string line;
    bool ready = false;
    if (!poll_read_line(fd_out_, line, 15000) || !mini_find_bool(line, "ready", ready) || !ready) {
        std::fprintf(stderr, "[ChatterGate] startup failed (%s); failing open\n", line.c_str());
        kill_locked();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        return false;
    }
    std::fprintf(stderr, "[ChatterGate] ready (drop if ignore & resp<%.2f & open<%.2f)\n",
                 cfg_.drop_below, cfg_.open_below);
    return true;
}

bool ChatterGate::start() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.native_model_path.empty()) {
        auto m = std::make_unique<SidechatModel>();
        std::string err;
        if (m->load(cfg_.native_model_path, cfg_.cpu_threads, &err)) {
            m->set_agent(cfg_.agent);
            native_model_ = std::move(m);
            std::fprintf(stderr, "[ChatterGate] native Sidechat GGUF ready (%s, agent=%s, drop if ignore & resp<%.2f & open<%.2f)\n",
                         cfg_.native_model_path.c_str(), cfg_.agent.name.c_str(), cfg_.drop_below, cfg_.open_below);
            return true;
        }
        std::fprintf(stderr, "[ChatterGate] failed to load native Sidechat GGUF (%s); failing open\n", err.c_str());
        return false;
    }
    return spawn_locked();
}

void ChatterGate::stop() {
    std::lock_guard<std::mutex> lk(mu_);
    native_model_.reset();
    kill_locked();
}

bool ChatterGate::check_recent_strong_wake(float & out_peak) const {
    if (cfg_.wake_events_path.empty()) return false;
    std::ifstream f(cfg_.wake_events_path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz <= 0) return false;
    const std::streamoff start = std::max<std::streamoff>(0, sz - 2048);
    f.seekg(start);
    std::string tail(static_cast<size_t>(sz - start), '\0');
    f.read(tail.data(), static_cast<std::streamsize>(tail.size()));

    // Walk lines in reverse looking for latest detected event
    std::vector<std::string> lines;
    std::istringstream iss(tail);
    std::string ln;
    while (std::getline(iss, ln)) {
        if (!ln.empty()) lines.push_back(ln);
    }
    const std::time_t now_t = std::time(nullptr);
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        bool detected = false;
        if (!mini_find_bool(*it, "detected", detected) || !detected) continue;
        std::string ts;
        double peak = 0.0;
        if (!mini_find_str(*it, "time", ts) || !mini_find_num(*it, "peak", peak)) return false;

        std::tm tm{};
        if (std::sscanf(ts.c_str(), "%d-%d-%dT%d:%d:%d",
                        &tm.tm_year, &tm.tm_mon, &tm.tm_mday, &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6) {
            return false;
        }
        tm.tm_year -= 1900;
        tm.tm_mon -= 1;
        tm.tm_isdst = -1;
        // handler.py writes local wall-clock ISO timestamp (time.strftime); also check UTC fallback
        const std::time_t ev_local = std::mktime(&tm);
        const double age_local     = std::difftime(now_t, ev_local);
        if (age_local >= -2.0 && age_local <= cfg_.wake_window_s && peak >= cfg_.strong_wake_peak) {
            out_peak = static_cast<float>(peak);
            return true;
        }
        return false;
    }
    return false;
}

std::pair<std::string, std::string> ChatterGate::check(
    const std::string &             text,
    const TranscriptPostProcessor * rules,
    const ChatterGateContext &      ctx) {
    if (text.empty()) return {text, "ChatterGate: empty"};
    if (ctx.speaker_blocked) {
        return {"", "ChatterGate: DROP (self-voice)"};
    }

    const size_t n_words = count_words(text);
    const bool kw_match  = (rules != nullptr) && rules->matches_pass_keyword(text);

    // 1. Determine wake confidence from live context (preferred) or wake events log fallback.
    float wake_peak = 0.0f;
    bool  has_strong_wake = false;
    bool  weak_unverified = false;
    if (ctx.has_wake_context) {
        wake_peak       = ctx.wake_peak;
        has_strong_wake = (wake_peak >= cfg_.strong_wake_peak);
        weak_unverified = !has_strong_wake && (wake_peak > 0.0f);
    } else if (check_recent_strong_wake(wake_peak)) {
        has_strong_wake = true;
    }

    // 2. Strong wakes (>= strong_wake_peak) bypass Sidechat-GGUF immediately.
    if (has_strong_wake) {
        char buf[80];
        std::snprintf(buf, sizeof(buf),
                      ctx.wake_verified_owner ? "ChatterGate: pass (strong owner wake %.2f)"
                                              : "ChatterGate: pass (strong wake %.2f)",
                      wake_peak);
        return {text, buf};
    }

    // 2b. Explicit Stage-2 literal wake-word confirmation (stt_confirm* / VAD-SPOTTER STT)
    //     + verified owner voice in clean speech (pb=0, clean SNR/logprob, non-followup,
    //     no utterance speaker mismatch) bypasses Sidechat-GGUF drop (INC-054).
    //     Unverified weak wakes (INC-028), non-owner/guest wakes, low-SNR/low-conf turns,
    //     playback wakes, and follow-up turns still run Sidechat-GGUF in full.
    static const bool stage2_owner_bypass_env = []() {
        const char * e = std::getenv("GGML_ARIFI_STAGE2_OWNER_SIDECHAT_BYPASS");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    if (cfg_.bypass_stage2_confirmed_owner &&
        stage2_owner_bypass_env &&
        ctx.has_wake_context &&
        ctx.wake_stage2_confirmed &&
        ctx.wake_verified_owner &&
        !ctx.wake_during_playback &&
        !ctx.in_followup_window &&
        !ctx.utt_owner_mismatch &&
        ctx.audio_snr_db >= cfg_.stage2_owner_min_snr_db &&
        (!ctx.asr_has_confidence || ctx.asr_avg_logprob >= cfg_.stage2_owner_min_logprob)) {
        char buf[112];
        std::snprintf(buf, sizeof(buf),
                      "ChatterGate: pass (stage2-confirmed owner wake %.2f, snr=%.1fdB)",
                      wake_peak, ctx.audio_snr_db);
        return {text, buf};
    }

    // 3. On weak unverified wakes, drop severely garbled low-confidence ASR hallucinations
    // (e.g. muffled phone/TV audio turning into bogus short commands like "Close the device.").
    if (weak_unverified && ctx.asr_has_confidence && ctx.asr_avg_logprob < cfg_.weak_wake_min_logprob) {
        const bool short_clear_kw = kw_match && n_words <= 6 && ctx.asr_avg_logprob >= (cfg_.weak_wake_min_logprob - 0.30f);
        if (!short_clear_kw) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "ChatterGate: DROP (weak wake %.2f + low-conf ASR %.2f, snr=%.1fdB)",
                          wake_peak, ctx.asr_avg_logprob, ctx.audio_snr_db);
            return {"", buf};
        }
    }

    // 4. Short-command keyword bypass ONLY for bounded utterances (<= max_keyword_bypass_words),
    // never for long multi-sentence TV/YouTube monologues that happen to contain "room"/"music"/"youtube".
    if (kw_match && n_words <= cfg_.max_keyword_bypass_words && !ctx.in_followup_window) {
        return {text, "ChatterGate: pass (keyword)"};
    }

    // 5. Short <=2-word bypass applies to explicit normal turns, NOT weak unverified wakes or zero-wake follow-ups
    // (during zero-wake follow-up, multi-turn Sidechat decides whether "Yes please" answers Jarvis vs side chatter!).
    if (n_words <= 2 && !weak_unverified && !ctx.in_followup_window) {
        return {text, "ChatterGate: pass (short)"};
    }

    const float eff_drop = ctx.in_followup_window
        ? std::max(cfg_.drop_below, 0.42f)
        : (weak_unverified ? std::max(cfg_.drop_below, cfg_.weak_wake_drop_below) : cfg_.drop_below);
    const float eff_open = ctx.in_followup_window
        ? std::max(cfg_.open_below, 0.42f)
        : (weak_unverified ? std::max(cfg_.open_below, cfg_.weak_wake_drop_below) : cfg_.open_below);

    if (native_model_ && native_model_->is_loaded()) {
        const std::string spk = ctx.speaker.empty() ? "Speaker 1" : ctx.speaker;
        return native_model_->gate_transcript(text, eff_drop, eff_open, ctx.history, spk, ctx.over_agent);
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (pid_ <= 0 || !process_alive(pid_)) {
        if (std::chrono::steady_clock::now() >= next_retry_) {
            spawn_locked();
        }
        if (pid_ <= 0) return {text, "ChatterGate: fail-open (not running)"};
    }

    const std::string req = "{\"text\":\"" + json_escape_str(text) + "\"}\n";
    std::string resp;
    if (!poll_write_all(fd_in_, req.data(), req.size(), cfg_.timeout_ms) ||
        !poll_read_line(fd_out_, resp, cfg_.timeout_ms)) {
        kill_locked();
        next_retry_ = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        return {text, "ChatterGate: fail-open (timeout)"};
    }

    std::string err_str;
    if (mini_find_str(resp, "error", err_str)) {
        return {text, "ChatterGate: fail-open (" + err_str + ")"};
    }
    std::string decision;
    double respond = 1.0, open = 1.0, ms = 0.0;
    (void) mini_find_str(resp, "decision", decision);
    (void) mini_find_num(resp, "respond", respond);
    (void) mini_find_num(resp, "open", open);
    (void) mini_find_num(resp, "ms", ms);

    char note[160];
    if (decision == "ignore" && respond < eff_drop && open < eff_open) {
        std::snprintf(note, sizeof(note), "ChatterGate: DROP (%s, resp=%.3f, open=%.3f, %.1f ms)",
                      decision.c_str(), respond, open, ms);
        return {"", note};
    }
    std::snprintf(note, sizeof(note), "ChatterGate: pass (%s, resp=%.3f, open=%.3f, %.1f ms)",
                  decision.c_str(), respond, open, ms);
    return {text, note};
}

} // namespace llama_voice
