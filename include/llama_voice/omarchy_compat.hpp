#pragma once

#include "llama_voice/platform.hpp"
#include "llama_voice/silero_vad.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif

namespace llama_voice {

inline std::string trim_ascii_copy(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

// Constant-time string comparison for Bearer API keys (no early-exit timing oracle).
inline bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    const size_t max_len = (a.size() > b.size()) ? a.size() : b.size();
    volatile unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

inline bool verify_bearer_authorization(std::string_view auth_header, std::string_view expected_key) {
    if (expected_key.empty()) return true;
    const std::string trimmed = trim_ascii_copy(auth_header);
    const std::string expected = "Bearer " + std::string(expected_key);
    return constant_time_equals(trimmed, expected);
}

// Load Bearer secret from --api-key-file (fails closed if explicitly provided but unreadable/empty)
// or from environment variable (e.g. VOICE_API_KEY; empty env leaves loopback open for local dev).
inline bool load_api_key_secret(
    const std::string & api_key_file,
    std::string &       out_key,
    const char *        env_name = "VOICE_API_KEY",
    std::string *       err      = nullptr) {
    out_key.clear();
    if (!api_key_file.empty()) {
        std::ifstream ifs(api_key_file, std::ios::binary);
        if (!ifs) {
            if (err) *err = "failed to open --api-key-file: " + api_key_file;
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        out_key = trim_ascii_copy(ss.str());
        if (out_key.empty()) {
            if (err) *err = "--api-key-file is empty: " + api_key_file;
            return false;
        }
        return true;
    }
    if (env_name && env_name[0] != '\0') {
        if (const char * ev = std::getenv(env_name); ev && ev[0] != '\0') {
            out_key = trim_ascii_copy(ev);
        }
    }
    return true;
}

// Map Omarchy Voice presets ("woman", "man") and standard OpenAI TTS voice aliases
// onto native Kokoro-82M voice IDs. Returns empty view if not an alias.
inline std::string_view resolve_voice_preset_alias(std::string_view requested) {
    std::string low;
    low.reserve(requested.size());
    for (char c : requested) {
        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (low == "woman" || low == "alloy") return "af_heart";
    if (low == "man"   || low == "onyx")  return "am_michael";
    if (low == "ash")     return "am_adam";
    if (low == "coral")   return "af_bella";
    if (low == "echo")    return "am_echo";
    if (low == "fable")   return "bf_emma";
    if (low == "nova")    return "af_nova";
    if (low == "sage")    return "af_sarah";
    if (low == "shimmer") return "af_sky";
    return {};
}

// Bounded LRU per-session Silero VAD v5 state store for POST /v1/audio/vad (Omarchy voice-lite contract).
class VadSessionStore {
public:
    static constexpr size_t kMaxSessions = 16;

    struct ScoreResult {
        float prob    = 0.0f;
        bool  speech  = false;
        bool  pending = false;
    };

    void reset(std::string_view session_id) {
        const std::string key = normalize_session_id(session_id);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->entry.vad_state.reset();
            it->second->entry.tail.clear();
            it->second->entry.last_prob = 0.0f;
            touch_locked(it->second);
        }
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return map_.size();
    }

    template <typename VadModel>
    ScoreResult score(
        const VadModel &       vad,
        std::span<const float> samples_16k,
        std::string_view       session_id,
        bool                   reset_first = false,
        float                  threshold   = 0.5f) {
        const std::string key = normalize_session_id(session_id);
        std::lock_guard<std::mutex> lk(mu_);
        SessionNode * node = get_or_create_locked(key, vad);
        if (reset_first) {
            node->entry.vad_state.reset();
            node->entry.tail.clear();
            node->entry.last_prob = 0.0f;
        }
        if (samples_16k.empty()) {
            return ScoreResult{node->entry.last_prob, node->entry.last_prob >= threshold, !node->entry.tail.empty()};
        }
        node->entry.tail.insert(node->entry.tail.end(), samples_16k.begin(), samples_16k.end());
        constexpr size_t kWin = SileroVadModel::kWindowSamples; // 512 samples (32 ms @ 16 kHz)
        size_t pos = 0;
        float  best_prob = 0.0f;
        bool   ran_any   = false;
        while (pos + kWin <= node->entry.tail.size()) {
            const float p = vad.process_chunk(
                std::span<const float>(node->entry.tail.data() + pos, kWin),
                node->entry.vad_state);
            if (!ran_any || p > best_prob) best_prob = p;
            ran_any = true;
            pos += kWin;
        }
        if (pos > 0) {
            node->entry.tail.erase(node->entry.tail.begin(), node->entry.tail.begin() + static_cast<std::ptrdiff_t>(pos));
            node->entry.last_prob = best_prob;
        }
        const float out_prob = ran_any ? best_prob : node->entry.last_prob;
        return ScoreResult{out_prob, out_prob >= threshold, !node->entry.tail.empty()};
    }

private:
    struct Entry {
        SileroVadModel::State vad_state;
        std::vector<float>    tail;
        float                 last_prob = 0.0f;
    };
    struct SessionNode {
        std::string key;
        Entry       entry;
    };

    static std::string normalize_session_id(std::string_view raw) {
        std::string k = trim_ascii_copy(raw);
        if (k.empty()) return "default";
        if (k.size() > 64) k.resize(64);
        return k;
    }

    void touch_locked(std::list<SessionNode>::iterator it) {
        lru_.splice(lru_.begin(), lru_, it);
    }

    template <typename VadModel>
    SessionNode * get_or_create_locked(const std::string & key, const VadModel & vad) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            touch_locked(it->second);
            return &(*it->second);
        }
        while (lru_.size() >= kMaxSessions) {
            map_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(SessionNode{key, Entry{vad.make_state(), {}, 0.0f}});
        map_[key] = lru_.begin();
        return &lru_.front();
    }

    mutable std::mutex mu_;
    std::list<SessionNode> lru_;
    std::unordered_map<std::string, std::list<SessionNode>::iterator> map_;
};

// Lightweight Silero-VAD trailing-silence EOT fallback for POST /v1/audio/turn when --srota-turn is not loaded.
template <typename VadModel>
inline float estimate_silero_turn_eot_prob(const VadModel & vad, std::span<const float> samples_16k) {
    if (samples_16k.size() < static_cast<size_t>(SileroVadModel::kWindowSamples)) {
        return 0.0f;
    }
    auto st = vad.make_state();
    const auto probs = vad.process_stream(samples_16k, st);
    if (probs.empty()) return 0.0f;
    int last_speech_idx = -1;
    for (int i = 0; i < static_cast<int>(probs.size()); ++i) {
        if (probs[static_cast<size_t>(i)] >= 0.45f) last_speech_idx = i;
    }
    if (last_speech_idx < 0) return 0.05f; // Pure silence, no utterance to complete
    const int trailing_silent_frames = static_cast<int>(probs.size()) - 1 - last_speech_idx;
    const float trailing_ms = static_cast<float>(trailing_silent_frames) * 32.0f;
    // Smooth logistic transition centered at ~360 ms trailing silence
    const float x = (trailing_ms - 360.0f) / 110.0f;
    return std::clamp(1.0f / (1.0f + std::exp(-x)), 0.01f, 0.99f);
}

struct ParsedHttpUrl {
    std::string host = "127.0.0.1";
    int         port = 8086;
    std::string path = "/health";
    bool        ok   = false;
};

inline ParsedHttpUrl parse_http_health_url(std::string_view url) {
    ParsedHttpUrl out;
    std::string s = trim_ascii_copy(url);
    if (s.empty()) {
        out.ok = true;
        return out;
    }
    if (s.rfind("http://", 0) == 0) {
        s.erase(0, 7);
    } else if (s.rfind("https://", 0) == 0) {
        return out; // Plain loopback HTTP only
    }
    const size_t slash = s.find('/');
    const std::string authority = (slash == std::string::npos) ? s : s.substr(0, slash);
    out.path = (slash == std::string::npos) ? "/health" : s.substr(slash);
    if (out.path.empty()) out.path = "/health";
    const size_t colon = authority.rfind(':');
    if (colon != std::string::npos) {
        out.host = authority.substr(0, colon);
        try {
            out.port = std::stoi(authority.substr(colon + 1));
        } catch (...) {
            return out;
        }
    } else {
        out.host = authority;
        out.port = 80;
    }
    if (out.host.empty() || out.port <= 0 || out.port > 65535) return out;
    out.ok = true;
    return out;
}

// Probe GET /health with optional Bearer key without exposing secrets in process argv.
// Returns 0 on HTTP 200, 1 on connection/auth/non-200 failure.
inline int run_http_health_check(std::string_view url, std::string_view api_key) {
    const ParsedHttpUrl u = parse_http_health_url(url);
    if (!u.ok) return 1;

    addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo * res = nullptr;
    const std::string port_s = std::to_string(u.port);
    if (::getaddrinfo(u.host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        return 1;
    }

    platform::SocketHandle fd = platform::kInvalidSocket;
    for (addrinfo * p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd == platform::kInvalidSocket) continue;
#ifdef _WIN32
        DWORD tv = 5000;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
        timeval tv{};
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        if (::connect(fd, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) {
            break;
        }
        platform::close_socket(fd);
        fd = platform::kInvalidSocket;
    }
    ::freeaddrinfo(res);
    if (fd == platform::kInvalidSocket) return 1;

    std::ostringstream req;
    req << "GET " << u.path << " HTTP/1.1\r\n"
        << "Host: " << u.host << ":" << u.port << "\r\n";
    if (!api_key.empty()) {
        req << "Authorization: Bearer " << api_key << "\r\n";
    }
    req << "Connection: close\r\n\r\n";
    const std::string rstr = req.str();
    size_t sent = 0;
    while (sent < rstr.size()) {
        const auto n = ::send(fd, rstr.data() + sent, static_cast<int>(rstr.size() - sent), platform::kSendFlags);
        if (n <= 0) {
            platform::close_socket(fd);
            return 1;
        }
        sent += static_cast<size_t>(n);
    }

    char buf[512];
    const auto got = ::recv(fd, buf, sizeof(buf) - 1, 0);
    platform::close_socket(fd);
    if (got <= 0) return 1;
    buf[got] = '\0';
    std::string_view line(buf, static_cast<size_t>(got));
    const size_t eol = line.find("\r\n");
    if (eol != std::string_view::npos) line = line.substr(0, eol);
    return (line.find(" 200") != std::string_view::npos) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// L-063B: Risk-Tiered STT Confidence Gating & Dialogue Exit Phrase Detection
// -----------------------------------------------------------------------------

enum class RiskTier {
    Reversible  = 0, // Normal actions (lights, dictation, navigation): threshold 0.85
    Destructive = 1, // Irreversible / high-impact actions (locks, delete, send): threshold 0.92
    Screen      = 2, // Visual/on-screen read-only queries: threshold 0.78
};

inline float risk_tier_threshold(RiskTier tier) noexcept {
    switch (tier) {
        case RiskTier::Destructive: return 0.92f;
        case RiskTier::Screen:      return 0.78f;
        case RiskTier::Reversible:
        default:                    return 0.85f;
    }
}

inline const char * risk_tier_name(RiskTier tier) noexcept {
    switch (tier) {
        case RiskTier::Destructive: return "destructive";
        case RiskTier::Screen:      return "screen";
        case RiskTier::Reversible:
        default:                    return "reversible";
    }
}

inline bool parse_risk_tier(std::string_view raw, RiskTier & out) {
    std::string low = trim_ascii_copy(raw);
    for (char & c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "reversible" || low == "normal" || low == "standard") {
        out = RiskTier::Reversible;
        return true;
    }
    if (low == "destructive" || low == "high" || low == "critical") {
        out = RiskTier::Destructive;
        return true;
    }
    if (low == "screen" || low == "readonly" || low == "low") {
        out = RiskTier::Screen;
        return true;
    }
    return false;
}

// Convert mean token log-probability (<= 0.0) into calibrated [0, 1] confidence.
inline float confidence_from_avg_logprob(float avg_logprob) noexcept {
    if (!std::isfinite(avg_logprob)) return 0.0f;
    if (avg_logprob >= 0.0f) return 1.0f;
    if (avg_logprob <= -20.0f) return 0.0f;
    return std::clamp(std::exp(avg_logprob), 0.0f, 1.0f);
}

struct RiskGateDecision {
    bool         allowed    = false;
    float        confidence = 0.0f;
    float        threshold  = 0.85f;
    RiskTier     tier       = RiskTier::Reversible;
    const char * reason     = "below_threshold";
};

inline RiskGateDecision evaluate_risk_gate(
    float    avg_logprob,
    RiskTier tier,
    float    threshold_override = -1.0f) noexcept {
    RiskGateDecision d;
    d.tier       = tier;
    d.threshold  = (threshold_override > 0.0f && threshold_override <= 1.0f)
                       ? threshold_override
                       : risk_tier_threshold(tier);
    d.confidence = confidence_from_avg_logprob(avg_logprob);
    d.allowed    = d.confidence >= d.threshold;
    d.reason     = d.allowed ? "pass" : "below_threshold";
    return d;
}

// Match clean short exit phrases ("stop", "goodbye", "bye", "exit", "quit", "end dialogue", "cancel")
// without false-triggering on longer sentences that merely contain those words.
inline bool is_dialogue_exit_phrase(std::string_view raw) {
    std::string norm;
    norm.reserve(raw.size());
    bool prev_space = true;
    for (char c : raw) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u)) {
            norm.push_back(static_cast<char>(std::tolower(u)));
            prev_space = false;
        } else if (!prev_space) {
            norm.push_back(' ');
            prev_space = true;
        }
    }
    while (!norm.empty() && norm.back() == ' ') norm.pop_back();
    if (norm.empty()) return false;
    return norm == "stop" ||
           norm == "stop listening" ||
           norm == "goodbye" ||
           norm == "good bye" ||
           norm == "bye" ||
           norm == "bye bye" ||
           norm == "exit" ||
           norm == "quit" ||
           norm == "cancel" ||
           norm == "end dialogue" ||
           norm == "stop dialogue";
}

} // namespace llama_voice
