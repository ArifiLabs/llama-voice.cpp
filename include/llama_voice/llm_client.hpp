#pragma once

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace llama_voice {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Sub-100 ms SSE chunk-0 reasoning telemetry emitted by ArifiLabs/llama.cpp >= 89e4b6354d (--reasoning-auto):
//   {"reasoning_auto":{"engaged":true,"mode":"tools","trig":"entropy","tok_idx":1,"lp":-1.24,"entropy":2.18}}
struct LlmReasoningAutoTelemetry {
    bool        present = false;
    bool        engaged = false;
    std::string mode;
    std::string trig;
    int         tok_idx = 0;
    double      lp      = 0.0;
    double      entropy = 0.0;
};

struct LlmStreamConfig {
    std::string base_url;         // e.g. "http://127.0.0.1:8080/v1" or "http://127.0.0.1:8080"
    std::string model;            // e.g. "default" or model name
    std::string api_key;          // optional Bearer token
    std::string system_prompt;    // optional system instruction
    int         max_tokens  = 256;
    float       temperature = 0.7f;
    int         timeout_s   = 30;
    // Adaptive reasoning control for llama.cpp v1.2.5-dev (--reasoning-auto / chat_template_kwargs):
    //   "" / "server": omit override (defer strictly to server --reasoning-auto)
    //   "auto":        fast zero-thinking for short home/status commands, deep thinking for analytical queries
    //   "parallel":    2-slot Think-While-Talking (Anchor slot 0 + background EP thinker slot 1 + Verdict Guard)
    //   "on" / "off":  force enable_thinking true/false
    std::string reasoning_mode;
    int         id_slot = -1;            // Optional llama-server KV slot pinning (-1 = auto)
    std::vector<std::string> stop;       // Optional stop strings for clause-by-clause steering
    std::vector<std::pair<std::string, std::string>> extra_headers; // e.g. X-Voice-Speaker, X-Voice-Prosody
};

// Lightweight zero-VRAM classifier for voice query complexity so simple spoken commands
// ("turn off the kitchen lights", "what time is it") skip thinking tokens (~175 ms TTFT)
// while multi-step reasoning, math, coding, or comparisons unlock full thinking.
inline bool voice_query_needs_reasoning(const std::string & user_text) {
    std::string low;
    low.reserve(user_text.size());
    size_t words = 0;
    bool in_w = false;
    for (unsigned char c : user_text) {
        const char lc = static_cast<char>(std::tolower(c));
        low.push_back(lc);
        if (std::isalnum(c)) {
            if (!in_w) { ++words; in_w = true; }
        } else {
            in_w = false;
        }
    }
    if (words >= 16) return true;
    static const char * const kDeepCues[] = {
        "why ", "explain ", "compare ", "analyze ", "calculate ", "compute ",
        "debug ", "optimize ", "benchmark ", "architecture", "difference between",
        "pros and cons", "tradeoff", "trade-off", "step by step", "how does ",
        "what causes ", "figure out", "design ", "plan ", "research ", "summarize ",
    };
    for (const char * cue : kDeepCues) {
        if (low.find(cue) != std::string::npos) return true;
    }
    return false;
}

// Sophon-Realtime v2 / AmphionLive dual-stream bridge acknowledgment picker:
// Emits a crisp, natural spoken acknowledgment (< 600 ms) while deep thinking or
// an async tool call executes in the background, never inventing facts or numbers.
inline std::string select_thinking_bridge_phrase(const std::string & user_text, bool is_tool_call, uint64_t turn_seq = 0) {
    std::string low;
    for (unsigned char c : user_text) low.push_back(static_cast<char>(std::tolower(c)));
    if (is_tool_call || low.find("check") != std::string::npos ||
        low.find("weather") != std::string::npos || low.find("search") != std::string::npos ||
        low.find("status") != std::string::npos) {
        static const char * const kToolBridges[] = {
            "Let me check that for you.",
            "Checking that right now.",
            "One moment, pulling that up.",
        };
        return kToolBridges[turn_seq % 3u];
    }
    static const char * const kThinkBridges[] = {
        "Let me think through that.",
        "Good question, one second.",
        "Give me a moment on that.",
    };
    return kThinkBridges[turn_seq % 3u];
}

namespace detail {

inline std::string llm_json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

inline bool llm_extract_json_string_field(const std::string & json, const char * field_key, std::string & out) {
    // Look for "delta":{... "<field>":"..." ...} (or fallback "message":{... "<field>":"..." ...})
    size_t anchor = json.find("\"delta\"");
    if (anchor == std::string::npos) anchor = json.find("\"message\"");
    if (anchor == std::string::npos) anchor = 0;
    const size_t klen = std::strlen(field_key);
    const size_t key = json.find(field_key, anchor);
    if (key == std::string::npos) return false;
    size_t pos = json.find(':', key + klen);
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size() || json[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < json.size()) {
        const char c = json[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < json.size()) {
            const char e = json[pos++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'u' && pos + 4 <= json.size()) {
                unsigned int cp = 0;
                for (int k = 0; k < 4; ++k) {
                    const char h = json[pos + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                }
                pos += 4;
                if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800u) {
                    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else {
                    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool llm_extract_delta_content(const std::string & json, std::string & out) {
    return llm_extract_json_string_field(json, "\"content\"", out);
}

inline bool llm_extract_delta_reasoning(const std::string & json, std::string & out) {
    return llm_extract_json_string_field(json, "\"reasoning_content\"", out) ||
           llm_extract_json_string_field(json, "\"reasoning\"", out);
}

inline size_t llm_find_obj_key_value_pos(const std::string & obj, const char * key) {
    const size_t klen = std::strlen(key);
    size_t search_from = 0;
    while (search_from < obj.size()) {
        const size_t kpos = obj.find(key, search_from);
        if (kpos == std::string::npos) return std::string::npos;
        size_t pos = kpos + klen;
        while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
        if (pos < obj.size() && obj[pos] == ':') {
            ++pos;
            while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
            return pos;
        }
        search_from = kpos + klen;
    }
    return std::string::npos;
}

inline bool llm_extract_obj_string(const std::string & obj, const char * key, std::string & out) {
    size_t pos = llm_find_obj_key_value_pos(obj, key);
    if (pos == std::string::npos || pos >= obj.size() || obj[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < obj.size()) {
        const char c = obj[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < obj.size()) {
            out.push_back(obj[pos++]);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool llm_extract_obj_bool(const std::string & obj, const char * key, bool & out) {
    const size_t pos = llm_find_obj_key_value_pos(obj, key);
    if (pos == std::string::npos) return false;
    if (obj.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (obj.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

inline bool llm_extract_obj_number(const std::string & obj, const char * key, double & out) {
    const size_t pos = llm_find_obj_key_value_pos(obj, key);
    if (pos == std::string::npos || pos >= obj.size()) return false;
    char * endp = nullptr;
    const double val = std::strtod(obj.c_str() + pos, &endp);
    if (endp == obj.c_str() + pos) return false;
    out = val;
    return true;
}

// Extract SSE chunk-0 `reasoning_auto` telemetry emitted by ArifiLabs/llama.cpp >= 89e4b6354d.
// Supports BOTH wire schemas:
//   1. Real flat 89e4b6354d schema:  "reasoning_auto":"fast"|"escalated", "reasoning_auto_escalated":true|false
//   2. Extended nested object schema: "reasoning_auto":{"engaged":true,"mode":"tools","trig":"entropy","tok_idx":1,"lp":-1.2,"entropy":2.1}
inline bool llm_extract_reasoning_auto(const std::string & json, LlmReasoningAutoTelemetry & out) {
    out = LlmReasoningAutoTelemetry{};
    const size_t val_pos = llm_find_obj_key_value_pos(json, "\"reasoning_auto\"");
    if (val_pos != std::string::npos && val_pos < json.size()) {
        if (json[val_pos] == '"') {
            std::string state_str;
            if (llm_extract_obj_string(json, "\"reasoning_auto\"", state_str)) {
                out.present = true;
                out.mode    = state_str;
                out.engaged = (state_str == "escalated" || state_str == "thinking" || state_str == "on");
                bool esc_flag = false;
                if (llm_extract_obj_bool(json, "\"reasoning_auto_escalated\"", esc_flag)) {
                    out.engaged = esc_flag;
                }
                out.trig = out.engaged ? "escalated" : "fast";
                return true;
            }
        } else if (json[val_pos] == '{') {
            int depth = 0;
            bool in_str = false;
            size_t oe = std::string::npos;
            for (size_t i = val_pos; i < json.size(); ++i) {
                const char c = json[i];
                if (c == '"' && (i == 0 || json[i - 1] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) { oe = i; break; }
                }
            }
            if (oe != std::string::npos) {
                const std::string slice = json.substr(val_pos, oe - val_pos + 1);
                out.present = true;
                (void) llm_extract_obj_bool(slice, "\"engaged\"", out.engaged);
                (void) llm_extract_obj_string(slice, "\"mode\"", out.mode);
                (void) llm_extract_obj_string(slice, "\"trig\"", out.trig);
                double v = 0.0;
                if (llm_extract_obj_number(slice, "\"tok_idx\"", v)) out.tok_idx = static_cast<int>(v);
                if (llm_extract_obj_number(slice, "\"lp\"", v))      out.lp      = v;
                if (llm_extract_obj_number(slice, "\"entropy\"", v)) out.entropy = v;
                return true;
            }
        }
    }
    bool esc_only = false;
    if (llm_extract_obj_bool(json, "\"reasoning_auto_escalated\"", esc_only)) {
        out.present = true;
        out.engaged = esc_only;
        out.mode    = esc_only ? "escalated" : "fast";
        out.trig    = out.mode;
        return true;
    }
    return false;
}

// Streaming splitter for inline <think>...</think> reasoning tags so thinking tokens
// route to `thought_out` (for response.thought.delta) and are NEVER spoken out loud by TTS!
struct ThinkTagFilter {
    bool        in_think = false;
    std::string carry;

    void feed(const std::string & chunk, std::string & spoken_out, std::string & thought_out) {
        carry += chunk;
        while (!carry.empty()) {
            const std::string tag = in_think ? "</think>" : "<think>";
            const size_t pos = carry.find(tag);
            if (pos != std::string::npos) {
                if (pos > 0) {
                    if (in_think) thought_out.append(carry, 0, pos);
                    else          spoken_out.append(carry, 0, pos);
                }
                carry.erase(0, pos + tag.size());
                in_think = !in_think;
                continue;
            }
            // Hold back up to (tag.size() - 1) trailing bytes if they could start a partial tag
            size_t safe = carry.size();
            const size_t max_hold = std::min(carry.size(), tag.size() - 1);
            for (size_t h = max_hold; h > 0; --h) {
                if (tag.compare(0, h, carry, carry.size() - h, h) == 0) {
                    safe = carry.size() - h;
                    break;
                }
            }
            if (safe > 0) {
                if (in_think) thought_out.append(carry, 0, safe);
                else          spoken_out.append(carry, 0, safe);
                carry.erase(0, safe);
            }
            break;
        }
    }

    void flush(std::string & spoken_out, std::string & thought_out) {
        if (!carry.empty()) {
            if (in_think) thought_out += carry;
            else          spoken_out += carry;
            carry.clear();
        }
    }
};

inline bool parse_http_url(const std::string & url, std::string & host, std::string & port, std::string & path) {
    std::string s = url;
    if (s.rfind("http://", 0) == 0) s.erase(0, 7);
    else if (s.rfind("https://", 0) == 0) return false; // plain HTTP local/LAN bridge
    const size_t slash = s.find('/');
    const std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
    path = (slash == std::string::npos) ? "" : s.substr(slash);
    while (!path.empty() && path.back() == '/') path.pop_back();
    if (path.empty()) path = "/v1/chat/completions";
    else if (path.size() >= 3 && path.compare(path.size() - 3, 3, "/v1") == 0) path += "/chat/completions";
    else if (path.find("/chat/completions") == std::string::npos) path += "/chat/completions";

    const size_t colon = hostport.rfind(':');
    if (colon != std::string::npos) {
        host = hostport.substr(0, colon);
        port = hostport.substr(colon + 1);
    } else {
        host = hostport;
        port = "80";
    }
    return !host.empty() && !port.empty();
}

} // namespace detail

// Pure C++20 streaming HTTP/1.1 SSE OpenAI Chat Completions client (connects directly to llama.cpp server).
// Calls `on_delta(text)` for each streamed spoken assistant token and optional `on_thought(text)` for
// reasoning_content / <think>...</think> tokens; stops immediately if `cancel` becomes true.
inline bool stream_openai_chat(
    const LlmStreamConfig &                                    cfg,
    const std::vector<ChatMessage> &                           messages,
    const std::function<bool(const std::string &)> &           on_delta,
    const std::atomic<bool> &                                  cancel,
    std::string *                                              full_out          = nullptr,
    std::string *                                              err               = nullptr,
    const std::function<bool(const std::string &)> &           on_thought        = {},
    const std::function<bool(const LlmReasoningAutoTelemetry &)> & on_reasoning_auto = {}) {
    std::string host, port, path;
    if (!detail::parse_http_url(cfg.base_url, host, port, path)) {
        if (err) *err = "Invalid --llm-url (expected http://host:port[/v1]): " + cfg.base_url;
        return false;
    }

    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        if (err) *err = "Failed to resolve LLM host: " + host;
        return false;
    }

#if defined(_WIN32)
    SOCKET sock = INVALID_SOCKET;
    auto close_s = [](SOCKET s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
    int sock = -1;
    auto close_s = [](int s) { if (s >= 0) ::close(s); };
#endif

    for (auto * p = res; p != nullptr; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
#if defined(_WIN32)
        if (sock == INVALID_SOCKET) continue;
        DWORD tv = static_cast<DWORD>(cfg.timeout_s * 1000);
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
        if (sock < 0) continue;
        struct timeval tv{};
        tv.tv_sec = cfg.timeout_s;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        if (::connect(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) break;
        close_s(sock);
#if defined(_WIN32)
        sock = INVALID_SOCKET;
#else
        sock = -1;
#endif
    }
    ::freeaddrinfo(res);
#if defined(_WIN32)
    if (sock == INVALID_SOCKET) {
#else
    if (sock < 0) {
#endif
        if (err) *err = "Failed to connect to LLM server at " + host + ":" + port;
        return false;
    }

    // Build JSON request body
    std::string last_user;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "user") { last_user = it->content; break; }
    }
    std::ostringstream jb;
    jb << "{\"model\":\"" << detail::llm_json_escape(cfg.model.empty() ? "default" : cfg.model)
       << "\",\"stream\":true,\"cache_prompt\":true,\"max_tokens\":" << cfg.max_tokens
       << ",\"temperature\":" << cfg.temperature;
    if (cfg.id_slot >= 0) {
        jb << ",\"id_slot\":" << cfg.id_slot;
    }
    if (!cfg.stop.empty()) {
        jb << ",\"stop\":[";
        for (size_t si = 0; si < cfg.stop.size(); ++si) {
            if (si > 0) jb << ",";
            jb << "\"" << detail::llm_json_escape(cfg.stop[si]) << "\"";
        }
        jb << "]";
    }
    if (cfg.reasoning_mode == "on" || cfg.reasoning_mode == "off" || cfg.reasoning_mode == "auto") {
        const bool en_think = (cfg.reasoning_mode == "on") ||
                              (cfg.reasoning_mode == "auto" && voice_query_needs_reasoning(last_user));
        jb << ",\"chat_template_kwargs\":{\"enable_thinking\":" << (en_think ? "true" : "false") << "}";
    }
    jb << ",\"messages\":[";
    bool first = true;
    for (const auto & m : messages) {
        if (!first) jb << ",";
        first = false;
        jb << "{\"role\":\"" << detail::llm_json_escape(m.role)
           << "\",\"content\":\"" << detail::llm_json_escape(m.content) << "\"}";
    }
    jb << "]}";
    const std::string body = jb.str();

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Accept: text/event-stream\r\n";
    if (!cfg.api_key.empty()) {
        req << "Authorization: Bearer " << cfg.api_key << "\r\n";
    }
    for (const auto & kv : cfg.extra_headers) {
        if (!kv.first.empty() && !kv.second.empty()) {
            req << kv.first << ": " << kv.second << "\r\n";
        }
    }
    req << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string req_str = req.str();

    size_t sent = 0;
    while (sent < req_str.size()) {
        const auto n = ::send(sock, req_str.data() + sent, static_cast<int>(req_str.size() - sent), 0);
        if (n <= 0) {
            close_s(sock);
            if (err) *err = "Failed sending HTTP request to LLM server";
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    // Read HTTP headers + stream response body (handles both SSE text/event-stream and plain JSON fallback, chunked or raw)
    std::string hdr_buf;
    std::string raw_body;
    bool got_hdr = false;
    bool is_chunked = false;
    bool is_sse = false;
    int  http_status = 0;

    std::string sse_line_buf;
    std::string chunk_buf;
    size_t chunk_rem = 0;
    bool chunk_expect_crlf = false;
    bool done_stream = false;
    bool reasoning_auto_seen = false;
    std::string accum;
    detail::ThinkTagFilter think_filter;

    auto emit_spoken_and_thought = [&](const std::string & spoken, const std::string & thought) -> bool {
        if (!thought.empty() && on_thought) {
            if (cancel.load() || !on_thought(thought)) {
                done_stream = true;
                return false;
            }
        }
        if (!spoken.empty()) {
            accum += spoken;
            if (cancel.load() || !on_delta(spoken)) {
                done_stream = true;
                return false;
            }
        }
        return true;
    };

    auto handle_body_bytes = [&](const char * data, size_t len) -> bool {
        if (!is_sse) {
            raw_body.append(data, len);
            return true;
        }
        sse_line_buf.append(data, len);
        size_t nl = 0;
        while ((nl = sse_line_buf.find('\n')) != std::string::npos) {
            std::string line = sse_line_buf.substr(0, nl);
            sse_line_buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) != 0) continue;
            std::string payload = line.substr(5);
            while (!payload.empty() && payload.front() == ' ') payload.erase(payload.begin());
            if (payload == "[DONE]") {
                std::string sp_rem, th_rem;
                think_filter.flush(sp_rem, th_rem);
                (void) emit_spoken_and_thought(sp_rem, th_rem);
                done_stream = true;
                return false;
            }
            if (!reasoning_auto_seen && on_reasoning_auto) {
                LlmReasoningAutoTelemetry ra;
                if (detail::llm_extract_reasoning_auto(payload, ra) && ra.present) {
                    reasoning_auto_seen = true;
                    if (cancel.load() || !on_reasoning_auto(ra)) {
                        done_stream = true;
                        return false;
                    }
                }
            }
            std::string r_delta;
            if (detail::llm_extract_delta_reasoning(payload, r_delta) && !r_delta.empty()) {
                if (!emit_spoken_and_thought({}, r_delta)) return false;
            }
            std::string delta;
            if (detail::llm_extract_delta_content(payload, delta) && !delta.empty()) {
                std::string sp, th;
                think_filter.feed(delta, sp, th);
                if (!emit_spoken_and_thought(sp, th)) return false;
            }
        }
        return true;
    };

    auto feed_chunked = [&](const char * data, size_t len) -> bool {
        chunk_buf.append(data, len);
        while (!chunk_buf.empty() && !done_stream) {
            if (chunk_expect_crlf) {
                if (chunk_buf.size() < 2) break;
                chunk_buf.erase(0, 2);
                chunk_expect_crlf = false;
            }
            if (chunk_rem == 0) {
                const size_t crlf = chunk_buf.find("\r\n");
                if (crlf == std::string::npos) break;
                const std::string hex = chunk_buf.substr(0, crlf);
                chunk_buf.erase(0, crlf + 2);
                try {
                    chunk_rem = std::stoull(hex, nullptr, 16);
                } catch (...) {
                    done_stream = true;
                    return false;
                }
                if (chunk_rem == 0) {
                    done_stream = true;
                    return false;
                }
            }
            const size_t take = std::min(chunk_rem, chunk_buf.size());
            if (take > 0) {
                const bool keep = handle_body_bytes(chunk_buf.data(), take);
                chunk_buf.erase(0, take);
                chunk_rem -= take;
                if (chunk_rem == 0) chunk_expect_crlf = true;
                if (!keep) return false;
            }
        }
        return !done_stream;
    };

    char rbuf[4096];
    while (!done_stream && !cancel.load()) {
        const auto n = ::recv(sock, rbuf, sizeof(rbuf), 0);
        if (n <= 0) break;
        if (!got_hdr) {
            hdr_buf.append(rbuf, static_cast<size_t>(n));
            const size_t he = hdr_buf.find("\r\n\r\n");
            if (he != std::string::npos) {
                got_hdr = true;
                const std::string hdrs = hdr_buf.substr(0, he);
                const std::string rest = hdr_buf.substr(he + 4);
                // Parse status code
                const size_t sp1 = hdrs.find(' ');
                if (sp1 != std::string::npos) http_status = std::atoi(hdrs.c_str() + sp1 + 1);
                std::string low = hdrs;
                for (char & c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                is_chunked = (low.find("transfer-encoding: chunked") != std::string::npos);
                is_sse     = (low.find("text/event-stream") != std::string::npos);
                if (http_status < 200 || http_status >= 300) {
                    close_s(sock);
                    if (err) *err = "LLM server returned HTTP " + std::to_string(http_status);
                    return false;
                }
                if (!rest.empty()) {
                    const bool ok = is_chunked ? feed_chunked(rest.data(), rest.size())
                                               : handle_body_bytes(rest.data(), rest.size());
                    if (!ok) break;
                }
            }
        } else {
            const bool ok = is_chunked ? feed_chunked(rbuf, static_cast<size_t>(n))
                                       : handle_body_bytes(rbuf, static_cast<size_t>(n));
            if (!ok) break;
        }
    }
    close_s(sock);

    // Non-streaming JSON fallback if LLM server ignored stream:true
    if (!is_sse && !raw_body.empty() && !cancel.load()) {
        std::string r_content;
        if (detail::llm_extract_delta_reasoning(raw_body, r_content) && !r_content.empty() && on_thought) {
            (void) on_thought(r_content);
        }
        std::string content;
        if (detail::llm_extract_delta_content(raw_body, content) && !content.empty()) {
            std::string sp, th;
            think_filter.feed(content, sp, th);
            think_filter.flush(sp, th);
            (void) emit_spoken_and_thought(sp, th);
        }
    }
    if (full_out) *full_out = accum;
    return got_hdr && http_status >= 200 && http_status < 300;
}

struct LlmPrewarmResult {
    bool   reachable    = false;
    bool   was_sleeping = false;
    bool   woke         = false;
    bool   zero_lm_head = false; // true when server accepted n_predict=0 / max_tokens=0 (skips LM-head/logits)
    int    http_status  = 0;
    double elapsed_ms   = 0.0;
};

struct LlmGpuBusyProbeResult {
    bool   reachable   = false;
    bool   supported   = false; // true when endpoint implements llama.cpp-style GET /slots
    bool   busy        = false; // true when at least one slot has is_processing=true
    int    http_status = 0;
    double elapsed_ms  = 0.0;
};

namespace detail {

inline bool parse_raw_http_url(const std::string & url, std::string & host, std::string & port, std::string & path) {
    std::string s = url;
    if (s.rfind("http://", 0) == 0) s.erase(0, 7);
    else if (s.rfind("https://", 0) == 0) return false;
    const size_t slash = s.find('/');
    const std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
    path = (slash == std::string::npos) ? "" : s.substr(slash);
    if (!hostport.empty() && hostport.front() == '[') {
        const size_t rb = hostport.find(']');
        if (rb == std::string::npos) return false;
        host = hostport.substr(1, rb - 1);
        if (rb + 1 < hostport.size() && hostport[rb + 1] == ':') {
            port = hostport.substr(rb + 2);
        } else {
            port = "80";
        }
        return !host.empty() && !port.empty();
    }
    const size_t colon = hostport.rfind(':');
    if (colon != std::string::npos) {
        host = hostport.substr(0, colon);
        port = hostport.substr(colon + 1);
    } else {
        host = hostport;
        port = "80";
    }
    return !host.empty() && !port.empty();
}

inline int http_oneshot_request(
    const std::string & host,
    const std::string & port,
    const std::string & method,
    const std::string & path,
    const std::string & body,
    int                 timeout_ms,
    std::string &       out_body) {
    out_body.clear();
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) return 0;

#if defined(_WIN32)
    SOCKET sock = INVALID_SOCKET;
    auto close_s = [](SOCKET s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
    int sock = -1;
    auto close_s = [](int s) { if (s >= 0) ::close(s); };
#endif

    for (auto * p = res; p != nullptr; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
#if defined(_WIN32)
        if (sock == INVALID_SOCKET) continue;
        DWORD tv = static_cast<DWORD>(timeout_ms);
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
        if (sock < 0) continue;
        struct timeval tv{};
        tv.tv_sec  = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        if (::connect(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) break;
        close_s(sock);
#if defined(_WIN32)
        sock = INVALID_SOCKET;
#else
        sock = -1;
#endif
    }
    ::freeaddrinfo(res);
#if defined(_WIN32)
    if (sock == INVALID_SOCKET) return 0;
#else
    if (sock < 0) return 0;
#endif

    std::ostringstream req;
    req << method << " " << (path.empty() ? "/" : path) << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n";
    if (!body.empty()) {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "Connection: close\r\n\r\n" << body;
    const std::string req_str = req.str();

    size_t sent = 0;
    while (sent < req_str.size()) {
        const auto n = ::send(sock, req_str.data() + sent, static_cast<int>(req_str.size() - sent), 0);
        if (n <= 0) {
            close_s(sock);
            return 0;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[2048];
    while (raw.size() < 65536) {
        const auto n = ::recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_s(sock);

    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) return 0;
    const size_t sp1 = raw.find(' ');
    const int status = (sp1 != std::string::npos && sp1 < he) ? std::atoi(raw.c_str() + sp1 + 1) : 0;
    out_body = raw.substr(he + 4);
    return status;
}

inline bool json_field_is_true(const std::string & json, const char * key) {
    const size_t pos = json.find(key);
    if (pos == std::string::npos) return false;
    size_t p = json.find(':', pos + std::strlen(key));
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    return json.compare(p, 4, "true") == 0;
}

inline bool json_any_field_is_true(const std::string & json, const char * key) {
    const size_t klen = std::strlen(key);
    if (klen == 0) return false;
    size_t pos = 0;
    while ((pos = json.find(key, pos)) != std::string::npos) {
        size_t p = json.find(':', pos + klen);
        if (p == std::string::npos) break;
        ++p;
        while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
        if (json.compare(p, 4, "true") == 0) return true;
        pos += klen;
    }
    return false;
}

} // namespace detail

// Returns true iff raw_url points to a local loopback HTTP server (127.x.x.x, localhost, or ::1).
// Used so dynamic GPU-contention probes never touch remote cloud or LAN LLM endpoints.
inline bool is_loopback_http_url(const std::string & raw_url) {
    if (raw_url.empty()) return false;
    std::string host, port, path;
    if (!detail::parse_raw_http_url(raw_url, host, port, path)) return false;
    std::string h;
    h.reserve(host.size());
    for (unsigned char c : host) h.push_back(static_cast<char>(std::tolower(c)));
    return h == "localhost" || h == "::1" || h == "127.0.0.1" || h.rfind("127.", 0) == 0;
}

// Fast (< 1 ms) local co-resident LLM GPU-activity probe for --vocoder-backend auto:
// queries GET /slots on a loopback llama.cpp server and reports busy=true iff any slot
// currently has "is_processing":true. Non-loopback URLs, unsupported endpoints (404/501),
// and timeouts fail closed to busy=false so idle TTS stays on the fastest GPU path.
inline LlmGpuBusyProbeResult probe_local_llm_gpu_busy(const std::string & raw_url, int timeout_ms = 25) {
    LlmGpuBusyProbeResult r;
    if (!is_loopback_http_url(raw_url)) return r;
    const auto t0 = std::chrono::steady_clock::now();
    std::string host, port, path;
    if (!detail::parse_raw_http_url(raw_url, host, port, path)) return r;
    std::string resp;
    const int st = detail::http_oneshot_request(host, port, "GET", "/slots", "", std::max(5, timeout_ms), resp);
    r.http_status = st;
    if (st >= 200 && st < 300) {
        r.reachable = true;
        r.supported = true;
        r.busy      = detail::json_any_field_is_true(resp, "\"is_processing\"");
    } else if (st > 0) {
        r.reachable = true;
        r.supported = false;
    }
    r.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

// Smart non-blocking wake pre-warm for llama.cpp servers (--sleep-idle-seconds / --cache-disk-dir):
//   - If given a base URL (e.g. "http://127.0.0.1:8080"), checks GET /props first (< 1 ms, zero KV touch).
//     Only sends POST /completion (n_predict=1, cache_prompt=false) when is_sleeping=true!
//   - If given an explicit endpoint path (e.g. "http://127.0.0.1:8080/completion" or "/wake"),
//     sends POST directly to that path.
inline LlmPrewarmResult prewarm_llm_endpoint(const std::string & raw_url, int timeout_ms = 5000) {
    LlmPrewarmResult r;
    const auto t0 = std::chrono::steady_clock::now();
    std::string host, port, path;
    if (!detail::parse_raw_http_url(raw_url, host, port, path)) return r;

    while (!path.empty() && path.back() == '/') path.pop_back();
    const bool smart_props_mode = path.empty() || path == "/v1";
    const std::string wake_body = "{\"prompt\":\"hi\",\"n_predict\":1,\"cache_prompt\":false}";
    std::string resp;

    if (smart_props_mode) {
        const int st = detail::http_oneshot_request(host, port, "GET", "/props", "", std::min(timeout_ms, 1500), resp);
        r.http_status = st;
        if (st >= 200 && st < 300) {
            r.reachable    = true;
            r.was_sleeping = detail::json_field_is_true(resp, "\"is_sleeping\"");
            if (r.was_sleeping) {
                const int wst = detail::http_oneshot_request(host, port, "POST", "/completion", wake_body, std::max(timeout_ms, 5000), resp);
                r.http_status = wst;
                r.woke        = (wst >= 200 && wst < 300);
            }
        }
    } else {
        const int wst = detail::http_oneshot_request(host, port, "POST", path, wake_body, timeout_ms, resp);
        r.http_status = wst;
        r.reachable   = (wst > 0);
        r.woke        = (wst >= 200 && wst < 300);
    }

    r.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

// Speculative LLM KV Prefix Pre-Warm: while the user is still finishing their sentence
// (triggered by StreamingSttStabilizer confirmed partial prefix or Srota-Turn approaching EoT),
// pre-populates llama.cpp's prompt KV cache with n_predict=0 + max_tokens=0 + cache_prompt=true
// (ArifiLabs/llama.cpp >= 89e4b6354d skips LM-head/logits completely for zero-overhead prefill;
// automatically falls back to max_tokens=1 if an older or third-party server returns HTTP 400/422).
inline LlmPrewarmResult prewarm_chat_prefix(
    const LlmStreamConfig &          cfg,
    const std::vector<ChatMessage> & messages,
    int                              timeout_ms = 2500) {
    LlmPrewarmResult r;
    const auto t0 = std::chrono::steady_clock::now();
    std::string host, port, path;
    if (!detail::parse_http_url(cfg.base_url, host, port, path)) return r;

    auto build_body = [&](int max_tok) -> std::string {
        std::ostringstream jb;
        jb << "{\"model\":\"" << detail::llm_json_escape(cfg.model.empty() ? "default" : cfg.model)
           << "\",\"stream\":false,\"cache_prompt\":true,\"n_predict\":" << max_tok
           << ",\"max_tokens\":" << max_tok << ",\"temperature\":0.0,\"messages\":[";
        bool first = true;
        for (const auto & m : messages) {
            if (!first) jb << ",";
            first = false;
            jb << "{\"role\":\"" << detail::llm_json_escape(m.role)
               << "\",\"content\":\"" << detail::llm_json_escape(m.content) << "\"}";
        }
        jb << "]}";
        return jb.str();
    };

    std::string resp;
    int st = detail::http_oneshot_request(host, port, "POST", path, build_body(0), timeout_ms, resp);
    if (st >= 200 && st < 300) {
        r.zero_lm_head = true;
    } else if (st == 400 || st == 422) {
        // Backwards-compatible fallback for older llama-server or third-party OpenAI endpoints
        st = detail::http_oneshot_request(host, port, "POST", path, build_body(1), timeout_ms, resp);
    }
    r.http_status = st;
    r.reachable   = (st > 0);
    r.woke        = (st >= 200 && st < 300);
    r.elapsed_ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

} // namespace llama_voice
