#include "llama_voice/higgs_encoder.hpp"
#include "llama_voice/kale_tts.hpp"
#include "llama_voice/kokoro_tts.hpp"
#include "llama_voice/moonshine_stt.hpp"
#include "llama_voice/omni_bridge.hpp"
#include "llama_voice/platform.hpp"
#include "llama_voice/reverb_tts.hpp"
#include "llama_voice/stream_chunker.hpp"
#include "llama_voice/stt_pipeline.hpp"
#include "llama_voice/studio_fx.hpp"
#include "llama_voice/vad.hpp"
#include "llama_voice/voice_isolator.hpp"
#include "llama_voice/dpdfnet.hpp"
#include "llama_voice/aec.hpp"
#include "llama_voice/beamformer.hpp"
#include "llama_voice/dereverb.hpp"
#include "llama_voice/mmse_lsa.hpp"
#include "llama_voice/wakeword.hpp"
#include "llama_voice/audio_codecs.hpp"
#include "llama_voice/llm_client.hpp"
#include "llama_voice/wav_io.hpp"
#include "llama_voice/websocket.hpp"
#include "llama_voice/whisper_stt.hpp"
#include "llama_voice/cohere_asr.hpp"
#include "llama_voice/diarize_utils.hpp"
#include "llama_voice/hotwords.hpp"
#include "llama_voice/pronunciation.hpp"
#include "llama_voice/silero_vad.hpp"
#include "llama_voice/turn_controller.hpp"
#include "llama_voice/wyoming_eos.hpp"
#include "llama_voice/speaker_id.hpp"
#include "llama_voice/speaker_memory.hpp"
#include "llama_voice/voice_directives.hpp"
#include "llama_voice/srota_turn.hpp"
#include "llama_voice/nemotron_diarizer.hpp"
#include "llama_voice/voxlock.hpp"
#include "llama_voice/qwen3_tts.hpp"
#include "llama_voice/breeze_tts.hpp"
#include "llama_voice/actor_router.hpp"
#include "llama_voice/speech_restorer.hpp"
#include "llama_voice/overtone.hpp"
#include "llama_voice/ap_bwe.hpp"
#include "llama_voice/streaming_stt_stabilizer.hpp"
#include "llama_voice/prosody_analyzer.hpp"
#include "llama_voice/npu_backend.hpp"
#include "llama_voice/webrtc_signaling.hpp"
#include "llama_voice/barge_in_tracker.hpp"
#include "llama_voice/async_delegator.hpp"
#include "llama_voice/omarchy_compat.hpp"
#include "llama_voice/think_while_talking.hpp"
#include "llama_voice/web_ui.hpp"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using llama_voice::platform::SocketHandle;
using llama_voice::platform::kInvalidSocket;
using llama_voice::platform::close_socket;

std::atomic<bool> g_stop{false};

void on_signal(int) {
    g_stop.store(true);
}

double max_rss_mb() {
    return llama_voice::platform::peak_rss_mb();
}

double cur_rss_mb() {
    return llama_voice::platform::current_rss_mb();
}

std::string json_escape(const std::string & s) {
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

// Lightweight JSON field extractors (zero external dependencies)
bool json_get_string(const std::string & src, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < src.size()) {
            char e = src[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 <= src.size()) {
                        auto parse_hex4 = [&](size_t p, uint32_t & v) -> bool {
                            v = 0;
                            for (size_t k = 0; k < 4; ++k) {
                                const char hc = src[p + k];
                                uint32_t d = 0;
                                if (hc >= '0' && hc <= '9') d = static_cast<uint32_t>(hc - '0');
                                else if (hc >= 'a' && hc <= 'f') d = static_cast<uint32_t>(hc - 'a' + 10);
                                else if (hc >= 'A' && hc <= 'F') d = static_cast<uint32_t>(hc - 'A' + 10);
                                else return false;
                                v = (v << 4) | d;
                            }
                            return true;
                        };
                        uint32_t cp = 0;
                        if (parse_hex4(pos, cp)) {
                            pos += 4;
                            // Handle UTF-16 surrogate pairs (\uD800..\uDBFF + \uDC00..\uDFFF)
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                                src[pos] == '\\' && src[pos + 1] == 'u') {
                                uint32_t lo = 0;
                                if (parse_hex4(pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    pos += 6;
                                }
                            }
                            if (cp < 0x80) {
                                out.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else if (cp < 0x10000) {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                    }
                    break;
                }
                default:   out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_get_number(const std::string & src, const std::string & key, double & out) {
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

bool json_get_bool(const std::string & src, const std::string & key, bool & out) {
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

bool json_get_string_array(const std::string & src, const std::string & key, std::vector<std::string> & out) {
    out.clear();
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != ':') return false;
    ++pos;
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    if (pos >= src.size() || src[pos] != '[') return false;
    ++pos;
    while (pos < src.size()) {
        while (pos < src.size() && (std::isspace(static_cast<unsigned char>(src[pos])) || src[pos] == ',')) ++pos;
        if (pos >= src.size() || src[pos] == ']') return true;
        if (src[pos] != '"') return false;
        ++pos;
        std::string item;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < src.size()) item.push_back(src[pos++]);
            else item.push_back(c);
        }
        if (!item.empty()) out.push_back(std::move(item));
    }
    return false;
}

// Find a key at top-level depth (depth == 1 inside the outer JSON object) and return value start index.
bool json_find_top_key_val(const std::string & src, const std::string & key, size_t & val_pos) {
    int depth = 0;
    bool in_str = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        if (in_str) {
            if (c == '\\' && i + 1 < src.size()) { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '{' || c == '[') { ++depth; continue; }
        if (c == '}' || c == ']') { --depth; continue; }
        if (c == '"') {
            if (depth == 1) {
                std::string k;
                size_t j = i + 1;
                while (j < src.size()) {
                    if (src[j] == '\\' && j + 1 < src.size()) { k.push_back(src[j + 1]); j += 2; continue; }
                    if (src[j] == '"') break;
                    k.push_back(src[j++]);
                }
                if (j < src.size() && src[j] == '"') {
                    size_t p = j + 1;
                    while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
                    if (p < src.size() && src[p] == ':') {
                        ++p;
                        while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
                        if (k == key && p < src.size()) {
                            val_pos = p;
                            return true;
                        }
                    }
                    i = j;
                    continue;
                }
            }
            in_str = true;
        }
    }
    return false;
}

bool json_get_object(const std::string & src, const std::string & key, std::string & out) {
    size_t pos = 0;
    if (!json_find_top_key_val(src, key, pos) || pos >= src.size() || src[pos] != '{') return false;
    const size_t start = pos;
    int depth = 0;
    bool in_str = false;
    for (size_t i = start; i < src.size(); ++i) {
        const char c = src[i];
        if (in_str) {
            if (c == '\\' && i + 1 < src.size()) { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) {
                out = src.substr(start, i - start + 1);
                return true;
            }
        }
    }
    return false;
}

bool json_get_top_string(const std::string & src, const std::string & key, std::string & out) {
    size_t pos = 0;
    if (!json_find_top_key_val(src, key, pos) || pos >= src.size() || src[pos] != '"') return false;
    const std::string slice = "\"" + key + "\":" + src.substr(pos);
    return json_get_string(slice, key, out);
}

std::string json_get_id_raw(const std::string & src) {
    size_t pos = 0;
    if (!json_find_top_key_val(src, "id", pos) || pos >= src.size()) return "null";
    if (src[pos] == '"') {
        size_t i = pos + 1;
        while (i < src.size()) {
            if (src[i] == '\\' && i + 1 < src.size()) { i += 2; continue; }
            if (src[i] == '"') return src.substr(pos, i - pos + 1);
            ++i;
        }
        return "null";
    }
    size_t i = pos;
    while (i < src.size() && src[i] != ',' && src[i] != '}' &&
           !std::isspace(static_cast<unsigned char>(src[i]))) {
        ++i;
    }
    const std::string tok = src.substr(pos, i - pos);
    return tok.empty() ? "null" : tok;
}

bool send_all(SocketHandle fd, const void * buf, size_t n) {
    const char * p = static_cast<const char *>(buf);
    size_t sent = 0;
    while (sent < n) {
        const auto chunk = static_cast<int>(std::min<size_t>(n - sent, 1u << 20));
        const auto w = ::send(fd, p + sent, chunk, llama_voice::platform::kSendFlags);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool is_recv_retryable() {
#ifdef _WIN32
    const int err = ::WSAGetLastError();
    return err == WSAETIMEDOUT || err == WSAEINTR || err == WSAEWOULDBLOCK;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}

bool recv_exact(SocketHandle fd, void * buf, size_t n) {
    char * p = static_cast<char *>(buf);
    size_t got = 0;
    while (got < n) {
        const auto chunk = static_cast<int>(std::min<size_t>(n - got, 1u << 20));
        const auto r = ::recv(fd, p + got, chunk, 0);
        if (r < 0 && is_recv_retryable()) {
            if (g_stop.load()) return false;
            continue;
        }
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool recv_line(SocketHandle fd, std::string & line, size_t max_len = 65536) {
    line.clear();
    char c = 0;
    while (line.size() < max_len) {
        const auto r = ::recv(fd, &c, 1, 0);
        if (r < 0 && is_recv_retryable()) {
            if (g_stop.load()) return false;
            continue;
        }
        if (r <= 0) return false;
        if (c == '\n') return true;
        if (c != '\r') line.push_back(c);
    }
    return false;
}

SocketHandle create_listen_socket(const std::string & host, int port) {
    SocketHandle fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kInvalidSocket) return kInvalidSocket;
    int yes = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        close_socket(fd);
        return kInvalidSocket;
    }
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        close_socket(fd);
        return kInvalidSocket;
    }
    if (::listen(fd, 16) < 0) {
        close_socket(fd);
        return kInvalidSocket;
    }
#ifdef _WIN32
    DWORD rcv_ms = 250;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&rcv_ms), sizeof(rcv_ms));
#else
    timeval tv{0, 250000}; // 250 ms accept timeout for clean shutdown
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    return fd;
}

std::string to_lower_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

float compute_audio_snr_db(std::span<const float> audio_16k, float & out_rms_dbfs) {
    if (audio_16k.empty()) {
        out_rms_dbfs = -96.0f;
        return 0.0f;
    }
    double total_sq = 0.0;
    for (float s : audio_16k) total_sq += static_cast<double>(s) * static_cast<double>(s);
    const double full_rms = std::sqrt(total_sq / static_cast<double>(audio_16k.size()));
    out_rms_dbfs = static_cast<float>(20.0 * std::log10(std::max(full_rms, 1e-6)));

    constexpr size_t kFrame = 320; // 20 ms @ 16 kHz
    const size_t n_frames = audio_16k.size() / kFrame;
    if (n_frames < 4) return 0.0f;
    std::vector<float> frame_db;
    frame_db.reserve(n_frames);
    for (size_t f = 0; f < n_frames; ++f) {
        double sq = 0.0;
        const size_t base = f * kFrame;
        for (size_t j = 0; j < kFrame; ++j) {
            const double v = static_cast<double>(audio_16k[base + j]);
            sq += v * v;
        }
        const double rms = std::sqrt(sq / static_cast<double>(kFrame));
        frame_db.push_back(static_cast<float>(20.0 * std::log10(std::max(rms, 1e-6))));
    }
    std::sort(frame_db.begin(), frame_db.end());
    const float p10 = frame_db[static_cast<size_t>(frame_db.size() * 0.10)];
    const float p90 = frame_db[std::min(frame_db.size() - 1, static_cast<size_t>(frame_db.size() * 0.90))];
    return std::clamp(p90 - p10, 0.0f, 60.0f);
}

bool matches_wake_phrase_stt(const std::string & model_name, const std::string & transcript) {
    if (transcript.empty()) return false;
    std::string norm;
    norm.reserve(transcript.size() + 2);
    norm.push_back(' ');
    for (unsigned char c : transcript) {
        if (std::isalnum(c)) norm.push_back(static_cast<char>(std::tolower(c)));
        else if (!norm.empty() && norm.back() != ' ') norm.push_back(' ');
    }
    if (norm.back() != ' ') norm.push_back(' ');

    const std::string ml = to_lower_ascii(model_name);
    if (ml.find("jarvis") != std::string::npos) {
        static const char * const kJarvisVariants[] = {
            "jarvis", "jarv", "arvis", "hrvis", "jar this", "jar is", "jar of",
            "jervis", "charvis", "darvis", "garvis", "hey jar", "hitch our",
            "our bus", "jar bus", "yard is", "jaws",
        };
        for (const char * v : kJarvisVariants) {
            if (norm.find(v) != std::string::npos) return true;
        }
        return false;
    }

    // Generic fallback for any custom wake-word model (e.g. "okay_nabu", "hey_mycroft", "alexa")
    std::string tok;
    for (size_t i = 0; i <= ml.size(); ++i) {
        const char c = (i < ml.size()) ? ml[i] : '_';
        if (c == '_' || c == '-' || c == ' ') {
            if (tok.size() >= 4 && tok != "okay" && norm.find(tok) != std::string::npos) {
                return true;
            }
            tok.clear();
        } else {
            tok.push_back(c);
        }
    }
    return false;
}

// High-precision speaker-agnostic phonetic wake matcher used for soft-ear near-miss rescue
// (prob in [nearmiss_threshold, eff_thresh)): excludes common unrelated English phrases
// like "jar of" or "our bus" so TV/radio dialogue stays at ~0% false alarms.
bool matches_wake_phrase_stt_strict(const std::string & model_name, const std::string & transcript) {
    if (transcript.empty()) return false;
    std::string norm;
    norm.reserve(transcript.size() + 2);
    norm.push_back(' ');
    for (unsigned char c : transcript) {
        if (std::isalnum(c)) norm.push_back(static_cast<char>(std::tolower(c)));
        else if (!norm.empty() && norm.back() != ' ') norm.push_back(' ');
    }
    if (norm.back() != ' ') norm.push_back(' ');

    const std::string ml = to_lower_ascii(model_name);
    if (ml.find("jarvis") != std::string::npos) {
        static const char * const kStrictJarvis[] = {
            " jarvis ", " jervis ", " jarves ", " jarvas ", " charvis ", " darvis ", " garvis ",
            " arvis ", " hrvis ", " hey jarv", " jarvis", " jervis",
        };
        for (const char * v : kStrictJarvis) {
            if (norm.find(v) != std::string::npos) return true;
        }
        return false;
    }
    return matches_wake_phrase_stt(model_name, transcript);
}

// Normalize a phrase to space-padded lowercase alphanumeric tokens (" hey atlas ") for exact boundary matching.
std::string normalize_wake_phrase(const std::string & s) {
    std::string norm;
    norm.reserve(s.size() + 2);
    norm.push_back(' ');
    for (unsigned char c : s) {
        if (std::isalnum(c)) norm.push_back(static_cast<char>(std::tolower(c)));
        else if (!norm.empty() && norm.back() != ' ') norm.push_back(' ');
    }
    if (norm.back() != ' ') norm.push_back(' ');
    return norm;
}

bool matches_wake_phrase_strict_or_custom(
    const std::string &              model_name,
    const std::string &              transcript,
    const std::vector<std::string> & custom_phrases) {
    if (transcript.empty()) return false;
    if (matches_wake_phrase_stt_strict(model_name, transcript)) return true;
    if (custom_phrases.empty()) return false;
    const std::string norm = normalize_wake_phrase(transcript);
    for (const auto & p : custom_phrases) {
        if (p.size() >= 3 && norm.find(p) != std::string::npos) return true;
    }
    return false;
}

struct WakeLlrCandidate {
    std::string phrase;
    std::string greeting_prefix; // Leading greeting ("Hey", "Hey,", "Okay", etc.) excluded from keyword-only LLR!
};

// Build Title-Case Moonshine SentencePiece wake phrase candidates (e.g. "hey_jarvis" -> "Hey Jarvis",
// "Hey, Jarvis", "Jarvis"; custom " hey atlas " -> "Hey Atlas", "Hey, Atlas") for ~4ms GPU cached LLR scoring.
std::vector<WakeLlrCandidate> build_wake_llr_phrases(
    const std::string &              model_name,
    const std::vector<std::string> & custom_phrases,
    bool                             allow_short_suffix = true) {
    auto to_title_words = [](const std::string & raw) -> std::vector<std::string> {
        std::vector<std::string> words;
        std::string cur;
        for (size_t i = 0; i <= raw.size(); ++i) {
            const unsigned char c = (i < raw.size()) ? static_cast<unsigned char>(raw[i]) : static_cast<unsigned char>(' ');
            if (std::isalnum(c)) {
                if (cur.empty()) cur.push_back(static_cast<char>(std::toupper(c)));
                else             cur.push_back(static_cast<char>(std::tolower(c)));
            } else if (!cur.empty()) {
                words.push_back(std::move(cur));
                cur.clear();
            }
        }
        return words;
    };

    std::vector<WakeLlrCandidate> out;
    auto add_unique = [&](const std::string & s, const std::string & pfx) {
        if (s.empty()) return;
        for (const auto & e : out) if (e.phrase == s) return;
        out.push_back({s, pfx});
    };
    auto add_from_words = [&](const std::vector<std::string> & ws) {
        if (ws.empty()) return;
        const std::string w0l = to_lower_ascii(ws[0]);
        const bool has_greeting = (ws.size() >= 2) && (w0l == "hey" || w0l == "okay" || w0l == "ok");
        std::string full;
        for (size_t i = 0; i < ws.size(); ++i) {
            if (i > 0) full.push_back(' ');
            full += ws[i];
        }
        add_unique(full, has_greeting ? ws[0] : "");
        if (ws.size() >= 2) {
            std::string with_comma = ws[0] + ",";
            for (size_t i = 1; i < ws.size(); ++i) {
                with_comma.push_back(' ');
                with_comma += ws[i];
            }
            add_unique(with_comma, has_greeting ? (ws[0] + ",") : "");
            if (allow_short_suffix && has_greeting && ws.back().size() >= 5) {
                add_unique(ws.back(), "");
            }
        }
    };

    add_from_words(to_title_words(model_name));
    for (const auto & cp : custom_phrases) {
        add_from_words(to_title_words(cp));
    }
    return out;
}

struct WakeLlrScore {
    llama_voice::MoonshinePhraseScore ps;
    float key_avg_logprob = -100.0f; // Mean log P over distinctive keyword tokens only (zero "Hey"/"," dilution!)
    float key_min_logprob = -100.0f; // Worst single-token log P inside the distinctive wake keyword
    float key_avg_margin  = -100.0f; // Mean LLR margin over distinctive keyword tokens only
};

struct WakeVerifyResult {
    bool        accepted        = true;
    std::string reason          = "pass";
    std::string speaker         = "unknown";
    float       speaker_cos     = 0.0f;
    float       self_cos        = 0.0f;
    std::string stt_text;
    std::string full_stt_text;   // Uncropped full-burst transcript preserved across prefix/crop rescues
    float       stt_logprob     = 0.0f;
    float       llr_avg         = -100.0f;
    float       llr_min         = -100.0f;
    float       llr_margin      = -100.0f;
    float       llr_min_margin  = -100.0f;
    float       llr_key_avg     = -100.0f;
    float       llr_key_min     = -100.0f;
    float       llr_key_margin  = -100.0f;
    std::string llr_phrase;
    double      llr_ms          = 0.0;
    double      ms              = 0.0;
    bool        verified_owner  = false;
    float       wake_speaker_cos = 0.0f;
    std::vector<float> speaker_emb;
};

// Pure-physics broadband SNR estimate (0.05 ms, 0 VRAM): ratio of 90th-percentile to 15th-percentile
// 20 ms frame RMS. Returns >= 10 dB on quiet/clean room audio and < 10 dB under continuous fan/chatter.
static float estimate_clip_snr_db(std::span<const float> audio) {
    constexpr size_t kFrame = 320; // 20 ms @ 16 kHz
    if (audio.size() < kFrame * 5) return 20.0f;
    std::vector<float> rms_vals;
    rms_vals.reserve(audio.size() / kFrame);
    for (size_t off = 0; off + kFrame <= audio.size(); off += kFrame) {
        double e = 0.0;
        for (size_t i = 0; i < kFrame; ++i) {
            const double v = static_cast<double>(audio[off + i]);
            e += v * v;
        }
        rms_vals.push_back(static_cast<float>(std::sqrt(e / static_cast<double>(kFrame) + 1e-12)));
    }
    if (rms_vals.size() < 5) return 20.0f;
    std::sort(rms_vals.begin(), rms_vals.end());
    const float n_floor = std::max(rms_vals[rms_vals.size() * 15 / 100], 1e-5f);
    const float s_peak  = std::max(rms_vals[rms_vals.size() * 90 / 100], n_floor);
    return 20.0f * std::log10(s_peak / n_floor);
}

// Extract a focused speech window (e.g. 1.5 s or 1.1 s @ 16 kHz) centered around the 200 ms active
// RMS energy peak so leading silence/residual fan noise in 2.5 s ring buffers cannot induce Moonshine
// <EOS> or "Thank you." hallucinations. Returns empty if input is already <= max_samples.
static std::vector<float> extract_active_speech_crop(
    std::span<const float> audio,
    size_t max_samples = 24000,
    size_t * out_start = nullptr) {
    if (audio.size() <= max_samples) return {};
    constexpr size_t kWin = 3200; // 200 ms
    constexpr size_t kHop = 320;  // 20 ms
    double best_e = -1.0;
    size_t best_center = audio.size() / 2;
    for (size_t off = 0; off + kWin <= audio.size(); off += kHop) {
        double e = 0.0;
        for (size_t i = 0; i < kWin; ++i) {
            const double v = static_cast<double>(audio[off + i]);
            e += v * v;
        }
        if (e > best_e) {
            best_e = e;
            best_center = off + kWin / 2;
        }
    }
    const size_t pre = (max_samples * 55) / 100; // 0.825 s before peak, 0.675 s after peak
    size_t start = (best_center > pre) ? (best_center - pre) : 0;
    if (start + max_samples > audio.size()) start = audio.size() - max_samples;
    if (out_start) *out_start = start;
    return std::vector<float>(audio.begin() + static_cast<std::ptrdiff_t>(start),
                              audio.begin() + static_cast<std::ptrdiff_t>(start + max_samples));
}

// Secondary Silero-VAD-guided speech crop (0.08 ms, 0 VRAM): used ONLY when the RMS crop failed on a
// noisy clip and Silero VAD places the vocal centroid >= 100 ms away from the RMS peak (e.g. a -6 dB
// fan gust hijacked the RMS energy peak).
static std::vector<float> extract_vad_speech_crop(
    std::span<const float> audio,
    size_t max_samples,
    const llama_voice::SileroVadModel * vad_m,
    size_t * out_start = nullptr) {
    static const bool allow_vad_crop = []() {
        const char * ev = std::getenv("GGML_ARIFI_WAKE_VAD_CROP");
        return !(ev && ev[0] == '0');
    }();
    if (!allow_vad_crop || !vad_m || !vad_m->is_loaded() || audio.size() <= max_samples) return {};
    auto vst = vad_m->make_state();
    auto probs = vad_m->process_stream(audio, vst);
    float max_p = 0.0f;
    for (float p : probs) max_p = std::max(max_p, p);
    const size_t w_chunks = std::max<size_t>(1, max_samples / static_cast<size_t>(llama_voice::SileroVadModel::kWindowSamples));
    if (max_p < 0.15f || probs.size() <= w_chunks) return {};
    double cur_sum = 0.0;
    for (size_t i = 0; i < w_chunks; ++i) cur_sum += probs[i];
    double best_sum = cur_sum;
    size_t best_s   = 0;
    std::vector<double> win_sums(probs.size() - w_chunks + 1, 0.0);
    win_sums[0] = cur_sum;
    for (size_t s = 1; s + w_chunks <= probs.size(); ++s) {
        cur_sum += probs[s + w_chunks - 1] - probs[s - 1];
        win_sums[s] = cur_sum;
        if (cur_sum > best_sum) {
            best_sum = cur_sum;
            best_s   = s;
        }
    }
    double best_centered_err = 1e30;
    const double thresh = best_sum * 0.97;
    for (size_t s = 0; s < win_sums.size(); ++s) {
        if (win_sums[s] < thresh) continue;
        double wsum = 0.0, wpos = 0.0;
        for (size_t k = 0; k < w_chunks; ++k) {
            const double w = probs[s + k];
            wsum += w;
            wpos += w * (static_cast<double>(k) + 0.5);
        }
        const double centroid = (wsum > 1e-6) ? (wpos / wsum) : (0.5 * static_cast<double>(w_chunks));
        const double err = std::abs(centroid - 0.5 * static_cast<double>(w_chunks));
        if (err < best_centered_err) {
            best_centered_err = err;
            best_s = s;
        }
    }
    size_t start = best_s * static_cast<size_t>(llama_voice::SileroVadModel::kWindowSamples);
    if (start + max_samples > audio.size()) start = audio.size() - max_samples;
    if (out_start) *out_start = start;
    return std::vector<float>(audio.begin() + static_cast<std::ptrdiff_t>(start),
                              audio.begin() + static_cast<std::ptrdiff_t>(start + max_samples));
}

// Post-cascade Speech-Gated AGC (0 VRAM, <0.05 ms) to restore vocal amplitude after Pass-2 DPDFNet8.
static void apply_stage2_agc(std::vector<float> & audio) {
    if (audio.size() < 640) return;
    llama_voice::dsp::AgcConfig acfg;
    acfg.sample_rate   = 16000;
    acfg.target_rms_db = -18.0f;
    acfg.max_gain_db   = 15.0f;
    llama_voice::dsp::SpeechGatedAgc agc(acfg);
    agc.process_inplace(audio);
}

static float compute_clip_rms(std::span<const float> audio) {
    if (audio.empty()) return 0.0f;
    double sq = 0.0;
    for (float x : audio) sq += static_cast<double>(x) * static_cast<double>(x);
    return static_cast<float>(std::sqrt(sq / static_cast<double>(audio.size())));
}

// Monotonic joint bottleneck score for wake phrase LLR candidate selection: favors candidates with
// strong full-phrase + keyword-only log-prob AND strong worst keyword-token support (anti-homophone!).
static inline float wake_llr_joint_score(const WakeLlrScore & ws) {
    if (ws.ps.avg_logprob <= -99.0f) return -200.0f;
    return 0.5f * ws.ps.avg_logprob + 0.5f * ws.key_avg_logprob + 0.35f * ws.key_min_logprob;
}

struct VoiceEntry {
    std::string               name;
    std::string               description;
    llama_voice::VoiceProfile profile;
    llama_voice::SynthesisOptions defaults;
    std::string               source_dir;
};

struct ServerState {
    llama_voice::ReverbPipeline        pipeline;
    llama_voice::ReverbTtsModel        omnivoice;
    llama_voice::KaleTtsModel          kale;
    llama_voice::KokoroTtsModel        kokoro;
    llama_voice::Qwen3TtsModel         qwen3_tts;
    llama_voice::BreezeTtsModel        breeze_tts;
    llama_voice::MoonshineSttModel                  stt;
    llama_voice::WhisperSttModel                    whisper_stt;
    llama_voice::WhisperSttModel                    lazy_whisper_stt;
    llama_voice::CohereAsrModel                     cohere_stt;
    bool                                            stt_is_whisper      = false;
    bool                                            stt_is_cohere       = false;
    bool                                            stt_clean_mode      = false;
    bool                                            stt_word_timestamps = false;
    bool                                            stt_load_align      = true;
    bool                                            cohere_alignatt     = true;
    llama_voice::CohereAsrStreamLatency             cohere_stream_latency = llama_voice::CohereAsrStreamLatency::Balanced;
    int                                             realtime_lead_ms    = 1200; // audio-paced TTS lead buffer (ms; 0=unpaced)
    std::vector<float>                              cohere_stream_pcm;
    std::string                                     stt_lang            = "en";
    bool                                            stt_translate       = false;
    llama_voice::MoonshineDecodeOptions             stt_decode_opts;
    std::vector<std::pair<std::string, float>>      stt_base_hotwords;
    std::string                                     stt_hotwords_file;
    std::filesystem::file_time_type                 stt_hotwords_mtime{};
    bool                                            stt_hotwords_has_mtime = false;
    std::string                                     pronunciations_file;
    std::filesystem::file_time_type                 pronunciations_mtime{};
    bool                                            pronunciations_has_mtime = false;
    llama_voice::OmniAudioEncoder                   omni;
    llama_voice::SpeakerIdModel                     speaker_id;
    llama_voice::SileroVadModel                     vad;
    llama_voice::VoiceIsolatorModel                 voice_isolator;
    llama_voice::DpdfNetModel                       dpdfnet;
    llama_voice::DpdfNetModel::StatePtr             dpdfnet_stream_state;
    llama_voice::DpdfNetModel                       wake_dpdfnet;
    bool                                            isolator_is_dpdfnet = false;
    llama_voice::SpeechRestorerModel                restorer;
    std::string                                     restorer_path;
    bool                                            restorer_force_cpu  = false;
    float                                           restorer_cutoff_hz     = 4000.0f;
    float                                           tts_restorer_cutoff_hz = 8500.0f; // 8.5 kHz preserves 100% of 24 kHz actor timbre (4 kHz is for 8/16 kHz mics!)
    bool                                            tts_restore_enabled    = false;   // --tts-restore (LavaSR v2 studio mastering on TTS)
    bool                                            tts_restore_48k        = false;   // --tts-restore-48k (keep true 48 kHz on Wyoming too; HTTP defaults to true!)
    llama_voice::OvertoneModel                      overtone;
    std::string                                     overtone_path;
    bool                                            overtone_lazy          = true;    // Lazy-loaded by default (0 MiB idle VRAM; evicted after --lazy-idle-s)
    bool                                            overtone_force_cpu     = false;
    bool                                            overtone_pause_gate    = false;
    bool                                            tts_overtone_enabled   = false;   // --tts-overtone (opt-in 48 kHz Overtone finisher on /v1/audio/speech)
    std::atomic<int64_t>                            overtone_last_used_ms{0};
    llama_voice::ApBweModel                         ap_bwe;
    std::string                                     ap_bwe_path;
    bool                                            ap_bwe_lazy            = true;    // Lazy-loaded by default (0 MiB idle VRAM; evicted after --lazy-idle-s)
    bool                                            ap_bwe_force_cpu       = false;
    bool                                            ap_bwe_pause_gate      = false;
    bool                                            tts_ap_bwe_enabled     = false;   // --tts-ap-bwe (opt-in 48 kHz MIT AP-BWE finisher on /v1/audio/speech)
    std::atomic<int64_t>                            ap_bwe_last_used_ms{0};
    bool                                            omni_voices_all     = false; // --omni-voices all|*
    std::vector<std::string>                        omni_voices_list;            // --omni-voices jarvis,noir,hal9000,joker
    bool                                            breeze_voices_all   = false; // --breeze-voices all|*
    std::vector<std::string>                        breeze_voices_list;          // --breeze-voices jarvis,noir,hal9000,joker
    bool                                            breeze_actor_auto   = false; // --breeze-actor-auto
    bool                                            qwen3_actor_auto    = false; // --qwen3-actor-auto
    llama_voice::WakeAsrTurnLog                     wake_asr_log;                // Live last-32 wake + ASR incident ring buffer
    llama_voice::SrotaTurnModel                     srota_turn;
    std::string                                     srota_turn_path;
    bool                                            srota_turn_force_cpu = false;
    bool                                            srota_turn_va_hint   = true;
    std::mutex                                      srota_turn_mu;       // CPU-parallel lock (never stalls behind GPU TTS synth_mu!)
    llama_voice::NemotronDiarizerModel              diarizer;
    std::string                                     diarizer_path;
    bool                                            diarizer_force_cpu   = false;
    std::string                                     diarizer_preset      = "offline";
    std::mutex                                      diarizer_mu;         // CPU-parallel lock when --diarizer-cpu / --aux-cpu
    mutable std::mutex                              speaker_id_mu;       // CPU-parallel lock when --speaker-id-cpu / --aux-cpu
    mutable std::mutex                              cohere_stream_mu;    // Lightweight lock for Cohere PCM buffering (never stalls on GPU TTS!)
    mutable std::mutex                              pronunciations_mu;   // Lightweight lock for pronunciation file mtime / CRUD
    std::atomic<int>                                last_diar_active_speakers{0};
    std::atomic<float>                              last_diar_overlap_ratio{0.0f};
    llama_voice::VoxLockModel                       voxlock;
    std::string                                     voxlock_path;
    std::string                                     wake_voxlock_mode    = "off"; // "off" | "auto" | "always"
    std::map<std::string, llama_voice::VoxLockEnrollment> voxlock_enrollments;
    std::vector<float>                              wake_voxlock_ref_f32;
    std::string                                     wake_voxlock_speaker;
    llama_voice::VoxLockEnrollment                  wake_voxlock_enr;
    int64_t                                         wake_voxlock_ts_ms   = 0;
    std::atomic<uint64_t>                           wake_voxlock_runs{0};
    std::atomic<uint64_t>                           wake_voxlock_wins{0};
    std::mutex                                      voxlock_mu;
    llama_voice::NpuSidecarBackend                  npu;
    llama_voice::NpuOffloadPolicy                   npu_policy;
    bool                                            llm_bridge_ack       = true;
    bool                                            speculative_prefill  = true;
    struct ProactiveTurn {
        std::string text;
        std::string voice;
        std::string urgency = "normal"; // "low", "normal", "high"
        int64_t     queued_ms = 0;
    };
    mutable std::mutex                              proactive_mu;
    std::deque<ProactiveTurn>                       proactive_queue;
    std::atomic<int64_t>                            proactive_last_spoken_ms{0};
    int                                             proactive_cooldown_s = 10;
    std::atomic<uint64_t>                           speculative_prefills_fired{0};
    std::atomic<uint64_t>                           thinking_bridges_spoken{0};
    std::atomic<uint64_t>                           proactive_turns_spoken{0};
    llama_voice::AsyncTaskDelegator                 task_delegator;
    std::atomic<uint64_t>                           delegated_tasks_spoken{0};
    llama_voice::VadSessionStore                    vad_sessions;
    std::string                                     api_key;
    std::string                                     server_alias = "llama-voice";
    double                                          load_seconds = 0.0;
    int                                             server_threads = 0;
    mutable std::mutex                              speaker_cards_mu;
    std::unordered_map<std::string, llama_voice::SpeakerPersonCard> speaker_cards_cache;
    llama_voice::WakeWordEngine                     wake;
    std::unique_ptr<llama_voice::StreamingAudioFilter> audio_filter;
    llama_voice::TranscriptPostProcessor            transcript_rules;
    std::unique_ptr<llama_voice::ChatterGate>       chatter_gate;
    std::string                        reverb_path;
    std::string                        dac_path;
    bool                               reverb_lazy              = false;
    std::atomic<int64_t>               reverb_last_used_ms{0};
    std::string                        omnivoice_path;
    bool                               omnivoice_lazy           = false;
    bool                               omnivoice_prefer_fr      = true;
    std::atomic<int64_t>               omnivoice_last_used_ms{0};
    std::string                        clone_encoder_path;
    std::string                        voices_dir;
    std::string                        cues_dir;
    llama_voice::VoiceCueLibrary       cue_lib;
    std::atomic<uint32_t>              synth_seed_counter{100};
    llama_voice::SynthesisOptions      default_reverb_opts;
    std::string                        kale_path;
    std::string                        kokoro_path;
    bool                               kokoro_lazy              = false;
    int                                lazy_idle_s              = 300;
    std::atomic<int64_t>               kokoro_last_used_ms{0};
    std::string                        qwen3_tts_path;
    std::string                        qwen3_dec_path;
    bool                               qwen3_tts_lazy           = true;
    bool                               qwen3_tts_force_cpu      = false;
    std::atomic<int64_t>               qwen3_tts_last_used_ms{0};
    std::vector<std::string>           qwen3_tts_speakers_cache;
    std::string                        breeze_tts_path;
    std::string                        breeze_dec_path;
    std::string                        breeze_enc_path;
    bool                               breeze_tts_lazy          = true;
    bool                               breeze_tts_force_cpu     = false;
    std::atomic<int64_t>               breeze_tts_last_used_ms{0};
    std::string                        stt_path;
    std::string                        lazy_whisper_stt_path;
    std::atomic<int64_t>               lazy_whisper_last_used_ms{0};
    std::string                        omni_path;
    std::string                        speaker_id_path;
    std::string                        speaker_dir;
    std::string                        speaker_memory_dir;
    bool                               speaker_tag_transcript = false;
    bool                               speaker_auto_adapt     = false;
    bool                               speaker_auto_guest     = false;
    llama_voice::SpeakerMemoryStore    speaker_memory;
    std::string                        vad_path;
    float                              vad_threshold          = 0.50f;
    bool                               wyoming_server_vad           = true;
    int                                wyoming_vad_silence_ms       = 800;
    float                              wyoming_vad_timeout_s        = 15.0f;
    bool                               wyoming_smart_eos            = true;
    int                                wyoming_smart_eos_ms         = 420;
    int                                wyoming_smart_eos_dangling_ms = 1100;
    std::string                        isolator_path;
    float                              audio_filter_blend = 0.35f;
    float                              audio_filter_attn_limit_db = -1.0f;
    llama_voice::DpdfNetNaturalOptions audio_filter_natural;
    bool                               audio_filter_adaptive = false;
    bool                               aec_enabled = false;
    llama_voice::dsp::AecConfig        aec_cfg;
    llama_voice::dsp::PlaybackRefRing  playback_ref_ring;
    mutable std::mutex                 aec_stats_mu;
    llama_voice::dsp::AecStats         live_aec_stats;
    bool                               beamform_enabled = false;
    llama_voice::dsp::BeamformerConfig beamform_cfg;
    bool                               dereverb_enabled = false;
    llama_voice::dsp::DereverbConfig   dereverb_cfg;
    std::string                        wake_path;
    llama_voice::WakeWordConfig        wake_cfg;
    std::string                        wake_flag_file;
    std::string                        wake_log_dir;
    std::deque<std::string>            recent_wake_events; // newest at back (capped at 50)
    bool                               wake_verify              = false;
    bool                               wake_verify_strong       = false;
    float                              wake_strong_thresh       = 0.62f;
    float                              wake_owner_min_cos       = 0.36f;
    float                              wake_block_min_cos       = 0.48f;
    float                              wake_nearmiss_min_logprob = -0.55f;
    float                              wake_followup_s          = 0.0f;
    bool                               wake_vad_spotter         = false;
    bool                               wake_llr                 = true;
    float                              wake_vad_min_logprob     = -0.68f;
    float                              wake_vad_cooldown_s      = 2.0f;
    std::vector<std::string>           wake_custom_phrases; // pre-normalized (" hey computer ")
    std::atomic<uint64_t>              wake_nearmiss_checked{0};
    std::atomic<uint64_t>              wake_nearmiss_rescued{0};
    std::atomic<uint64_t>              wake_vad_checked{0};
    std::atomic<uint64_t>              wake_vad_rescued{0};
    std::atomic<uint64_t>              followup_triggers{0};
    std::atomic<uint64_t>              followup_chatter_drops{0};
    int64_t                            last_tts_end_ms          = 0;
    int64_t                            followup_consumed_tts_ms = 0;
    int                                wake_followup_max_turns  = 3;
    int                                consecutive_followups    = 0;
    bool                               last_wake_allows_followup = false;
    std::vector<float>                 last_wake_speaker_emb;
    std::vector<float>                 last_conv_speaker_emb;
    std::string                        last_conv_speaker_name;
    int64_t                            last_conv_ts_ms          = 0;
    std::deque<std::pair<int64_t, llama_voice::SidechatTurn>> recent_turns; // guarded by last_wake_mu
    std::vector<std::string>           wake_block_speakers;
    std::string                        wake_playback_flag_file;
    float                              wake_playback_floor  = 0.60f;
    mutable std::mutex                 wake_flag_mu;
    mutable int64_t                    wake_flag_last_ms     = 0;
    mutable float                      wake_flag_cached      = 0.0f;
    mutable int64_t                    wake_playback_last_ms = 0;
    mutable bool                       wake_playback_cached  = false;
    mutable std::mutex                 last_wake_mu;
    int64_t                            last_wake_ms             = 0;
    float                              last_wake_peak           = 0.0f;
    bool                               last_wake_verified_owner = false;
    std::string                        last_wake_model;
    std::string                        last_wake_source;
    std::string                        last_wake_speaker;
    float                              last_wake_speaker_cos    = 0.0f;
    int64_t                            last_stt_ms              = 0;
    std::string                        last_stt_text;
    std::string                        last_stt_speaker;
    float                              last_stt_speaker_cos     = 0.0f;
    std::string                        voice_context_file;
    int                                wake_preroll_ms          = 0;
    mutable std::mutex                 wake_handoff_mu;
    std::vector<int16_t>               wake_handoff_pcm16;
    std::string                        wake_handoff_text;
    float                              wake_handoff_text_lp     = -10.0f;
    bool                               wake_handoff_has_cmd     = false;
    bool                               wake_handoff_includes_wake = false;
    int64_t                            wake_handoff_ts_ms       = 0;
    mutable std::mutex                 wake_log_mu;
    llama_voice::ReverbLoadOptions     load_opts;
    void *                             gpu_backend = nullptr;
    void *                             gpu_allocr  = nullptr;
    std::string                        gpu_backend_name;
    std::vector<llama_voice::KokoroVoiceInfo> kokoro_voices_cache;
    struct VoiceMetaEntry {
        std::string description;
        std::string language;
        std::string source_dir;
        std::string transcript;
        int         steps     = 12;
        bool        studio_fx = false;
    };
    struct SpeakerMetaEntry {
        std::string                    name;
        size_t                         samples         = 0;
        size_t                         adapted_samples = 0;
        float                          mean_intra_cos  = 0.0f;
        float                          min_intra_cos   = 0.0f;
        float                          threshold       = 0.38f;
        llama_voice::SpeakerPersonCard card;
    };
    mutable std::mutex                 meta_mu; // Lightweight read-only metadata snapshot lock (NEVER held across GPU/disk I/O)
    std::map<std::string, VoiceMetaEntry> voices_meta;
    std::string                        default_voice_meta;
    std::string                        voice_moods_json_meta = "{}";
    std::string                        voice_cues_json_meta  = "{}";
    std::vector<SpeakerMetaEntry>      speakers_meta;

    std::map<std::string, VoiceEntry>  voices;
    std::atomic<size_t>                voice_count_{0};
    std::string                        default_voice;
    std::string                        kale_default_voice;
    mutable std::mutex                 synth_mu;

    std::mutex & speaker_id_mutex() const noexcept {
        return use_gpu_for_speaker_id() ? synth_mu : speaker_id_mu;
    }

    // Mirror lightweight voice/default_voice/moods/cues metadata under meta_mu so Wyoming describe,
    // /health, /props, and connection setup NEVER block on synth_mu during long TTS runs.
    // Lock order invariant: if synth_mu is held, acquire meta_mu strictly inside synth_mu.
    void sync_voices_meta_locked() {
        std::map<std::string, VoiceMetaEntry> vm;
        for (const auto & [k, v] : voices) {
            vm[k] = VoiceMetaEntry{
                v.description, v.profile.language, v.source_dir,
                v.profile.transcript, v.defaults.sampler.steps, v.defaults.studio_fx};
        }
        const std::string moods_js = voice_moods_summary_json_locked();
        const std::string cues_js  = cue_lib.summary_json();
        std::lock_guard<std::mutex> mlk(meta_mu);
        voices_meta           = std::move(vm);
        default_voice_meta    = default_voice;
        voice_moods_json_meta = moods_js;
        voice_cues_json_meta  = cues_js;
    }
    std::atomic<int64_t>               last_activity_ms{0};
    std::atomic<bool>                  stt_stream_busy{false};
    std::atomic<bool>                  iso_stream_busy{false};
    llama_voice::LlmStreamConfig       llm_cfg;
    int                                idle_sleep_s = 0;
    bool                               stt_force_cpu        = false;
    bool                               speaker_id_force_cpu = false;
    bool                               tts_force_cpu        = false;
    std::string                        cpu_affinity_spec;
    std::string                        wake_prewarm_url;
    int                                wake_prewarm_cooldown_s = 15;
    std::atomic<int64_t>               wake_prewarm_last_ms{0};
    std::atomic<bool>                  wake_prewarm_inflight{false};
    std::atomic<uint64_t>              wake_prewarm_checks{0};
    std::atomic<uint64_t>              wake_prewarm_wakes{0};
    bool                               gpu_keepalive_enabled = false;
    std::atomic<int64_t>               active_turn_until_ms{0};
    std::atomic<uint64_t>              gpu_keepalive_pulses{0};

    void touch_active_turn(int64_t hold_ms = 8000) noexcept {
        if (!gpu_keepalive_enabled) return;
        const int64_t target = now_ms() + hold_ms;
        int64_t cur = active_turn_until_ms.load(std::memory_order_relaxed);
        while (target > cur && !active_turn_until_ms.compare_exchange_weak(cur, target, std::memory_order_relaxed)) {}
    }

    void maybe_pulse_gpu_keepalive() {
        if (!gpu_keepalive_enabled || !gpu_backend) return;
        const int64_t now = now_ms();
        if (now >= active_turn_until_ms.load(std::memory_order_relaxed)) return;
        if (now - last_activity_ms.load(std::memory_order_relaxed) < 40) return;
        std::unique_lock<std::mutex> lk(synth_mu, std::try_to_lock);
        if (!lk.owns_lock() || !any_gpu_loaded()) return;
        if (llama_voice::pulse_shared_gpu_keepalive(gpu_backend)) {
            gpu_keepalive_pulses.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool use_gpu_for_stt() const noexcept        { return load_opts.use_vulkan && !stt_force_cpu; }
    bool use_gpu_for_speaker_id() const noexcept { return load_opts.use_vulkan && !speaker_id_force_cpu; }
    bool use_gpu_for_tts() const noexcept        { return load_opts.use_vulkan && !tts_force_cpu; }

    void trigger_wake_prewarm() {
        if (wake_prewarm_url.empty()) return;
        const int64_t now = now_ms();
        const int64_t prev = wake_prewarm_last_ms.load(std::memory_order_relaxed);
        if (prev > 0 && (now - prev) < static_cast<int64_t>(wake_prewarm_cooldown_s) * 1000LL) return;
        bool expected = false;
        if (!wake_prewarm_inflight.compare_exchange_strong(expected, true)) return;
        wake_prewarm_last_ms.store(now, std::memory_order_relaxed);
        wake_prewarm_checks.fetch_add(1, std::memory_order_relaxed);
        const std::string url = wake_prewarm_url;
        std::thread([this, url]() {
            const auto res = llama_voice::prewarm_llm_endpoint(url, 5000);
            if (res.woke) {
                wake_prewarm_wakes.fetch_add(1, std::memory_order_relaxed);
                std::fprintf(stderr, "[WakePrewarm] Woke sleeping LLM at %s in %.1f ms (HTTP %d)\n",
                             url.c_str(), res.elapsed_ms, res.http_status);
            }
            wake_prewarm_inflight.store(false, std::memory_order_release);
        }).detach();
    }

    ~ServerState() {
        // Release ALL GPU model borrowers BEFORE freeing the shared GPU allocator & backend
        ap_bwe.unload();
        overtone.unload();
        restorer.unload();
        srota_turn.unload();
        diarizer.unload();
        qwen3_tts.unload();
        breeze_tts.unload();
        speaker_id.unload();
        voice_isolator.unload();
        dpdfnet_stream_state.reset();
        dpdfnet.unload();
        wake_dpdfnet.unload();
        omni.unload();
        stt.unload();
        whisper_stt.unload();
        lazy_whisper_stt.unload();
        cohere_stt.unload();
        kokoro.unload();
        omnivoice.unload();
        pipeline.unload();
        if (gpu_allocr) {
            llama_voice::free_shared_gpu_allocr(gpu_allocr);
            gpu_allocr = nullptr;
        }
        if (gpu_backend) {
            llama_voice::free_shared_gpu_backend(gpu_backend);
            gpu_backend = nullptr;
        }
    }

    bool has_llm() const noexcept      { return !llm_cfg.base_url.empty(); }

    bool has_reverb() const noexcept       { return !reverb_path.empty() && !dac_path.empty() && voice_count_.load(std::memory_order_acquire) > 0; }
    bool has_omnivoice() const noexcept    { return !omnivoice_path.empty() && !dac_path.empty(); }
    bool has_lazy_whisper() const noexcept { return !lazy_whisper_stt_path.empty(); }
    bool has_clone() const noexcept        { return !clone_encoder_path.empty() && !reverb_path.empty() && !dac_path.empty(); }
    bool has_kale() const noexcept     { return !kale_path.empty(); }
    bool has_kokoro() const noexcept   { return !kokoro_path.empty(); }
    bool has_qwen3_tts() const noexcept { return !qwen3_tts_path.empty() && !qwen3_dec_path.empty(); }
    bool use_gpu_for_qwen3_tts() const noexcept { return use_gpu_for_tts() && !qwen3_tts_force_cpu; }
    bool has_breeze_tts() const noexcept { return !breeze_tts_path.empty() && !breeze_dec_path.empty(); }
    bool use_gpu_for_breeze_tts() const noexcept { return use_gpu_for_tts() && !breeze_tts_force_cpu; }
    bool has_tts() const noexcept      { return has_reverb() || has_kale() || has_kokoro() || has_qwen3_tts() || has_breeze_tts(); }
    bool has_stt() const noexcept      { return !stt_path.empty(); }
    bool stt_is_moonshine() const noexcept { return has_stt() && !stt_is_whisper && !stt_is_cohere; }
    bool stt_has_llr()      const noexcept { return stt_is_moonshine() || stt_is_cohere; }
    size_t stt_hotword_count() const noexcept {
        if (stt_is_cohere)  return cohere_stt.hotword_count();
        if (stt_is_whisper) return whisper_stt.hotword_count();
        return stt.hotword_count();
    }
    bool has_omni() const noexcept     { return !omni_path.empty(); }
    bool has_speaker_id() const noexcept { return !speaker_id_path.empty(); }
    bool has_enrolled_speakers() const noexcept { return has_speaker_id() && speaker_id.gallery_size() > 0; }
    bool has_vad() const noexcept        { return !vad_path.empty() && vad.is_loaded(); }
    bool wyoming_server_vad_active() const noexcept { return wyoming_server_vad && has_vad(); }
    bool wyoming_smart_eos_active() const noexcept {
        return wyoming_server_vad_active() && wyoming_smart_eos && has_stt() && !stt_is_whisper;
    }
    bool has_isolator() const noexcept { return !isolator_path.empty() && audio_filter_blend > 0.0f; }
    bool iso_is_coupled_dpdfnet_16k() const noexcept {
        return has_isolator() && isolator_is_dpdfnet && dpdfnet.is_loaded() && dpdfnet.config().sample_rate == 16000;
    }
    bool has_any_audio_filter() const noexcept { return has_isolator() || audio_filter != nullptr; }
    bool has_restorer() const noexcept         { return !restorer_path.empty() && restorer.is_loaded(); }
    bool has_overtone() const noexcept         { return !overtone_path.empty(); }
    bool has_ap_bwe() const noexcept           { return !ap_bwe_path.empty(); }
    bool has_srota_turn() const noexcept       { return !srota_turn_path.empty() && srota_turn.is_loaded(); }
    bool has_diarizer() const noexcept         { return !diarizer_path.empty() && diarizer.is_loaded(); }
    bool has_voxlock() const noexcept          { return !voxlock_path.empty() && voxlock.is_loaded(); }
    bool wake_voxlock_active() const noexcept {
        static const bool env_off = []() {
            const char * e = std::getenv("GGML_ARIFI_WAKE_VOXLOCK");
            return e && e[0] == '0';
        }();
        return !env_off && has_voxlock() && wake_voxlock_mode != "off";
    }
    bool use_gpu_for_restorer() const noexcept { return load_opts.use_vulkan && !restorer_force_cpu; }
    bool use_gpu_for_overtone() const noexcept { return load_opts.use_vulkan && !overtone_force_cpu; }
    bool use_gpu_for_ap_bwe() const noexcept   { return load_opts.use_vulkan && !ap_bwe_force_cpu; }
    bool use_gpu_for_srota_turn() const noexcept { return load_opts.use_vulkan && !srota_turn_force_cpu; }
    bool use_gpu_for_diarizer() const noexcept { return load_opts.use_vulkan && !diarizer_force_cpu; }
    bool has_wake() const noexcept     { return !wake_path.empty() && wake.is_loaded(); }

    bool enqueue_proactive(const std::string & text, const std::string & voice, const std::string & urgency, int cooldown_s) {
        if (text.empty()) return false;
        const int64_t now = now_ms();
        const int eff_cd = (cooldown_s >= 0) ? cooldown_s : proactive_cooldown_s;
        if (urgency != "high" && eff_cd > 0) {
            const int64_t last = proactive_last_spoken_ms.load(std::memory_order_relaxed);
            if (last > 0 && (now - last) < static_cast<int64_t>(eff_cd) * 1000LL) return false;
        }
        std::lock_guard<std::mutex> lk(proactive_mu);
        if (proactive_queue.size() >= 16u) proactive_queue.pop_front();
        proactive_queue.push_back(ProactiveTurn{text, voice, urgency.empty() ? "normal" : urgency, now});
        return true;
    }

    bool pop_proactive(ProactiveTurn & out) {
        std::lock_guard<std::mutex> lk(proactive_mu);
        if (proactive_queue.empty()) return false;
        out = std::move(proactive_queue.front());
        proactive_queue.pop_front();
        return true;
    }

    size_t proactive_depth() const {
        std::lock_guard<std::mutex> lk(proactive_mu);
        return proactive_queue.size();
    }

    bool any_gpu_loaded() const noexcept {
        return (use_gpu_for_tts() && (pipeline.is_model_loaded() || pipeline.is_dac_loaded() || kokoro.is_loaded() || omnivoice.is_loaded())) ||
               (use_gpu_for_qwen3_tts() && qwen3_tts.is_loaded()) ||
               (use_gpu_for_breeze_tts() && breeze_tts.is_loaded()) ||
               (use_gpu_for_stt() && (stt.is_loaded() || whisper_stt.is_loaded() || lazy_whisper_stt.is_loaded() || cohere_stt.is_loaded())) ||
               voice_isolator.is_loaded() || omni.is_loaded() ||
               (use_gpu_for_speaker_id() && speaker_id.is_loaded()) ||
               (use_gpu_for_restorer() && restorer.is_loaded()) ||
               (use_gpu_for_overtone() && overtone.is_loaded()) ||
               (use_gpu_for_ap_bwe() && ap_bwe.is_loaded()) ||
               (use_gpu_for_srota_turn() && srota_turn.is_loaded()) ||
               (use_gpu_for_diarizer() && diarizer.is_loaded());
    }

    void register_voice_profile_unlocked(const std::string & base_name, llama_voice::VoiceProfile vp,
                                         const std::string & src_dir = "") {
        vp.name = base_name;
        const auto & def_sopts = default_reverb_opts;
        voices[base_name] = VoiceEntry{base_name, base_name + " (default)", vp, def_sopts, src_dir};

        auto fast_opts = def_sopts;
        fast_opts.sampler.steps = 12;
        fast_opts.sampler.speed = 1.00f;
        fast_opts.studio_fx     = true;
        voices[base_name + "_fast"] = {base_name + "_fast", base_name + " (12-step fast studio)", vp, fast_opts, src_dir};

        auto studio_opts = def_sopts;
        studio_opts.sampler.steps = 16;
        studio_opts.sampler.speed = 1.00f;
        studio_opts.studio_fx     = true;
        voices[base_name + "_studio"] = {base_name + "_studio", base_name + " (16-step studio)", vp, studio_opts, src_dir};

        auto brisk_opts = def_sopts;
        brisk_opts.sampler.steps           = 16;
        brisk_opts.sampler.speed           = 1.06f;
        brisk_opts.sampler.polish_bias     = 0.4f;
        brisk_opts.sampler.polish_guidance = 0.2f;
        brisk_opts.studio_fx               = def_sopts.studio_fx;
        voices[base_name + "_brisk"] = {base_name + "_brisk", base_name + " (16-step brisk)", vp, brisk_opts, src_dir};

        auto mild_opts = def_sopts;
        mild_opts.sampler.steps           = 16;
        mild_opts.sampler.speed           = 1.00f;
        mild_opts.sampler.polish_bias     = 0.4f;
        mild_opts.sampler.polish_guidance = 0.2f;
        mild_opts.studio_fx               = def_sopts.studio_fx;
        voices[base_name + "_mild"] = {base_name + "_mild", base_name + " (16-step mild)", vp, mild_opts, src_dir};

        if (default_voice.empty()) default_voice = base_name;
        voice_count_.store(voices.size(), std::memory_order_release);
        sync_voices_meta_locked();
    }

    bool remove_voice_locked(const std::string & base_name, bool * deleted_file = nullptr) {
        std::lock_guard<std::mutex> lk(synth_mu);
        bool removed = false;
        const std::string keys[5] = {
            base_name, base_name + "_fast", base_name + "_studio",
            base_name + "_brisk", base_name + "_mild"
        };
        for (const auto & k : keys) {
            if (voices.erase(k) > 0) removed = true;
        }
        if (deleted_file) *deleted_file = false;
        if (removed && !voices_dir.empty()) {
            std::error_code ec;
            const auto vpath = std::filesystem::path(voices_dir) / (base_name + ".voice");
            if (std::filesystem::exists(vpath, ec) && !ec) {
                if (std::filesystem::remove(vpath, ec) && !ec && deleted_file) *deleted_file = true;
            }
        }
        if (default_voice == base_name) {
            default_voice = voices.empty() ? std::string{} : voices.begin()->first;
        }
        voice_count_.store(voices.size(), std::memory_order_release);
        sync_voices_meta_locked();
        return removed;
    }

    bool has_kokoro_voice_cached(const std::string & voice_name) const {
        if (kokoro.is_loaded() && kokoro.has_voice(voice_name)) return true;
        for (const auto & kv : kokoro_voices_cache) {
            if (kv.id == voice_name) return true;
        }
        return false;
    }

    void * ensure_gpu_backend_locked() {
        if (!gpu_backend) {
            std::string bname;
            gpu_backend = llama_voice::create_shared_gpu_backend(
                load_opts.use_vulkan, load_opts.gpu_device, load_opts.cpu_threads, &bname);
            if (!bname.empty()) gpu_backend_name = bname;
        }
        if (gpu_backend && !gpu_allocr) {
            gpu_allocr = llama_voice::create_shared_gpu_allocr(gpu_backend);
        }
        return gpu_backend;
    }

    void * shared_gpu_allocr() const noexcept {
        return gpu_allocr;
    }

    double shared_gpu_scratch_mb() const noexcept {
        return static_cast<double>(llama_voice::shared_gpu_allocr_bytes(gpu_allocr)) / (1024.0 * 1024.0);
    }

    // Reclaim high-water GPU scratch after anomalous long-clip spikes (ggml_gallocr grows upward only).
    // Threshold 320 MB keeps normal 150-char streaming Reverb chunks (~220-270 MB) zero-churn warm
    // while immediately reclaiming >320-791 MB spikes after multi-paragraph syntheses.
    // Caller MUST hold synth_mu so no GPU graph is executing against gpu_allocr.
    void maybe_shrink_gpu_scratch_locked(double max_mb = 320.0) {
        if (!gpu_allocr || !gpu_backend) return;
        const double cur_mb = shared_gpu_scratch_mb();
        if (cur_mb <= max_mb) return;
        void * fresh = llama_voice::create_shared_gpu_allocr(gpu_backend);
        if (!fresh) return;
        void * old = gpu_allocr;
        gpu_allocr = fresh;
        auto rebind_gpu_allocr = [&](auto & m) {
            if (m.is_loaded() && m.raw_backend() == gpu_backend) {
                m.set_shared_allocr(fresh);
            }
        };
        if (use_gpu_for_tts() && (pipeline.is_model_loaded() || pipeline.is_dac_loaded())) {
            pipeline.set_shared_allocr(fresh);
        }
        rebind_gpu_allocr(omnivoice);
        rebind_gpu_allocr(kokoro);
        rebind_gpu_allocr(qwen3_tts);
        rebind_gpu_allocr(breeze_tts);
        rebind_gpu_allocr(cohere_stt);
        rebind_gpu_allocr(stt);
        rebind_gpu_allocr(speaker_id);
        rebind_gpu_allocr(restorer);
        rebind_gpu_allocr(overtone);
        rebind_gpu_allocr(ap_bwe);
        rebind_gpu_allocr(srota_turn);
        rebind_gpu_allocr(diarizer);
        llama_voice::free_shared_gpu_allocr(old);
        llama_voice::platform::trim_heap();
        std::fprintf(stderr, "[Server] Shrank shared GPU scratch %.1f MB -> 0.0 MB (re-allocates lean pool on next turn)\n", cur_mb);
    }

    void * shared_gpu_backend() const noexcept {
        if (gpu_backend) return gpu_backend;
        if (pipeline.is_loaded()) return pipeline.acoustic_model().raw_backend();
        if (kokoro.is_loaded()) return kokoro.raw_backend();
        if (stt.is_loaded()) return stt.raw_backend();
        if (whisper_stt.is_loaded()) return whisper_stt.raw_backend();
        if (cohere_stt.is_loaded()) return cohere_stt.raw_backend();
        return nullptr;
    }

    bool is_blocked_speaker_name(const std::string & name) const {
        const std::string nl = to_lower_ascii(name);
        if (nl.rfind("_self", 0) == 0 ||
            (nl.size() >= 5 && nl.compare(nl.size() - 5, 5, "_self") == 0)) {
            return true;
        }
        for (const auto & b : wake_block_speakers) {
            if (to_lower_ascii(b) == nl) return true;
        }
        return false;
    }

    bool is_playback_active() const {
        if (wake_playback_flag_file.empty()) return false;
        const int64_t now = now_ms();
        std::lock_guard<std::mutex> lk(wake_flag_mu);
        if (now - wake_playback_last_ms < 100) return wake_playback_cached;
        wake_playback_last_ms = now;
        wake_playback_cached  = false;
        std::error_code ec;
        if (std::filesystem::exists(wake_playback_flag_file, ec) && !ec) {
            const auto ftime = std::filesystem::last_write_time(wake_playback_flag_file, ec);
            if (!ec) {
                const auto age = std::filesystem::file_time_type::clock::now() - ftime;
                if (age < std::chrono::seconds(300)) {
                    wake_playback_cached = true;
                }
            }
        }
        return wake_playback_cached;
    }

    float read_wake_dynamic_floor() const {
        float tv_floor = 0.0f;
        if (!wake_flag_file.empty()) {
            const int64_t now = now_ms();
            std::lock_guard<std::mutex> lk(wake_flag_mu);
            if (now - wake_flag_last_ms >= 1000) {
                wake_flag_last_ms = now;
                wake_flag_cached  = 0.0f;
                std::ifstream f(wake_flag_file);
                if (f) {
                    std::string s;
                    std::getline(f, s);
                    char * endp = nullptr;
                    const float v = std::strtof(s.c_str(), &endp);
                    if (endp != s.c_str() && v > 0.0f && v <= 1.0f) {
                        wake_flag_cached = v;
                    }
                }
            }
            tv_floor = wake_flag_cached;
        }
        const float pb_floor = is_playback_active() ? wake_playback_floor : 0.0f;
        return std::max(tv_floor, pb_floor);
    }

    static std::string speaker_card_to_json(const llama_voice::SpeakerPersonCard & c) {
        std::ostringstream js;
        js << "{\"display_name\":\"" << json_escape(c.display_name)
           << "\",\"relationship\":\"" << json_escape(c.relationship)
           << "\",\"notes\":\"" << json_escape(c.notes)
           << "\",\"preferred_voice\":\"" << json_escape(c.preferred_voice)
           << "\",\"preferred_language\":\"" << json_escape(c.preferred_language) << "\"}";
        return js.str();
    }

    void sync_speaker_cards_cache_unlocked() {
        std::unordered_map<std::string, llama_voice::SpeakerPersonCard> fresh;
        std::vector<SpeakerMetaEntry> smeta;
        smeta.reserve(speaker_id.profiles().size());
        for (const auto & p : speaker_id.profiles()) {
            if (!p.card.empty()) fresh[p.name] = p.card;
            smeta.push_back(SpeakerMetaEntry{
                p.name, p.exemplars.size(), p.adapted_exemplars.size(), p.mean_intra_cos, p.min_intra_cos, p.threshold, p.card});
        }
        {
            std::lock_guard<std::mutex> clk(speaker_cards_mu);
            speaker_cards_cache = std::move(fresh);
        }
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            speakers_meta = std::move(smeta);
        }
    }

    bool get_speaker_card_cached(const std::string & name, llama_voice::SpeakerPersonCard & out) const {
        if (name.empty() || name == "unknown") return false;
        std::lock_guard<std::mutex> clk(speaker_cards_mu);
        const auto it = speaker_cards_cache.find(name);
        if (it == speaker_cards_cache.end() || it->second.empty()) return false;
        out = it->second;
        return true;
    }

    std::string build_voice_context_json_locked() const {
        const int64_t now = now_ms();
        const int64_t wake_age = (last_wake_ms > 0) ? std::max<int64_t>(0, now - last_wake_ms) : -1;
        const int64_t stt_age  = (last_stt_ms > 0)  ? std::max<int64_t>(0, now - last_stt_ms)  : -1;
        const std::string active_spk = (!last_stt_speaker.empty() && stt_age >= 0 && stt_age <= 30000)
            ? last_stt_speaker
            : (!last_wake_speaker.empty() ? last_wake_speaker : "unknown");
        const float active_cos = (!last_stt_speaker.empty() && stt_age >= 0 && stt_age <= 30000)
            ? last_stt_speaker_cos
            : last_wake_speaker_cos;
        llama_voice::SpeakerPersonCard active_card;
        const bool has_card = get_speaker_card_cached(active_spk, active_card);
        std::ostringstream js;
        js << "{\"speaker\":\"" << json_escape(active_spk)
           << "\",\"speaker_cos\":" << active_cos
           << ",\"verified_owner\":" << (last_wake_verified_owner ? "true" : "false")
           << ",\"wake_model\":\"" << json_escape(last_wake_model)
           << "\",\"wake_prob\":" << last_wake_peak
           << ",\"wake_source\":\"" << json_escape(last_wake_source)
           << "\",\"wake_age_ms\":" << wake_age
           << ",\"last_transcript\":\"" << json_escape(last_stt_text)
           << "\",\"transcript_speaker\":\"" << json_escape(last_stt_speaker)
           << "\",\"transcript_age_ms\":" << stt_age;
        if (has_card) {
            js << ",\"speaker_card\":" << speaker_card_to_json(active_card);
        }
        if (active_spk != "unknown" && !active_spk.empty()) {
            const std::string disp = (has_card && !active_card.display_name.empty()) ? active_card.display_name : active_spk;
            const std::string mctx = speaker_memory.query_context(active_spk, disp, last_stt_text, 4, 2, 480);
            if (!mctx.empty()) {
                js << ",\"speaker_memory_context\":\"" << json_escape(mctx) << "\"";
            }
        }
        js << ",\"timestamp_ms\":" << now << "}";
        return js.str();
    }

    void flush_voice_context_file_locked() const {
        if (voice_context_file.empty()) return;
        const std::string js = build_voice_context_json_locked();
        const std::string tmp = voice_context_file + ".tmp";
        std::error_code ec;
        const auto parent = std::filesystem::path(voice_context_file).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent, ec);
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(js.data(), static_cast<std::streamsize>(js.size()));
            ofs.close();
            std::filesystem::rename(tmp, voice_context_file, ec);
        }
    }

    std::string build_voice_context_json() const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        return build_voice_context_json_locked();
    }

    void record_wake_state(
        float               peak,
        bool                verified_owner,
        const std::string & spk,
        float               spk_cos,
        const std::string & model  = "",
        const std::string & source = "raw",
        std::vector<float>  spk_emb = {}) {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        last_wake_ms             = now_ms();
        last_wake_peak           = peak;
        last_wake_speaker        = spk;
        last_wake_speaker_cos    = spk_cos;
        if (!model.empty()) last_wake_model = model;
        last_wake_source         = source;
        if (source == "followup") {
            ++consecutive_followups;
            // Preserve the original waking speaker identity/embedding across follow-up turns
            // so random background speakers cannot drift or hijack the session.
            last_wake_verified_owner = last_wake_verified_owner || verified_owner;
            if (last_wake_speaker_emb.empty() && !spk_emb.empty()) {
                last_wake_speaker_emb = std::move(spk_emb);
            }
            last_wake_allows_followup = (consecutive_followups < wake_followup_max_turns);
        } else {
            consecutive_followups     = 0;
            last_wake_verified_owner  = verified_owner;
            last_wake_speaker_emb     = std::move(spk_emb);
            last_wake_allows_followup = true;
        }
        if (!last_wake_speaker_emb.empty() || (!spk.empty() && spk != "unknown")) {
            if (!last_wake_speaker_emb.empty()) last_conv_speaker_emb = last_wake_speaker_emb;
            if (!spk.empty() && spk != "unknown") last_conv_speaker_name = spk;
            last_conv_ts_ms = last_wake_ms;
        }
        flush_voice_context_file_locked();
        touch_active_turn(10000);
    }

    std::string get_recent_wake_model(double max_age_s) const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_wake_ms <= 0 || last_wake_model.empty()) return {};
        const double age_s = static_cast<double>(now_ms() - last_wake_ms) / 1000.0;
        return (age_s >= 0.0 && age_s <= max_age_s) ? last_wake_model : std::string{};
    }

    void record_stt_context(const std::string & text, const std::string & spk, float spk_cos) {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        last_stt_ms          = now_ms();
        last_stt_text        = text;
        last_stt_speaker     = spk;
        last_stt_speaker_cos = spk_cos;
        flush_voice_context_file_locked();
        touch_active_turn(10000);
    }

    void begin_wake_handoff_capture(
        std::span<const int16_t> initial_post_peak = {},
        bool                     has_cmd           = false,
        bool                     includes_wake     = false) {
        std::lock_guard<std::mutex> lk(wake_handoff_mu);
        wake_handoff_pcm16.clear();
        wake_handoff_text.clear();
        wake_handoff_text_lp       = -10.0f;
        wake_handoff_has_cmd       = has_cmd;
        wake_handoff_includes_wake = includes_wake && !initial_post_peak.empty();
        if (!initial_post_peak.empty()) {
            const int eff_ms = std::max(wake_preroll_ms, 4500);
            const size_t max_samp = static_cast<size_t>(std::max(0, eff_ms)) * 16u;
            const size_t take = std::min(initial_post_peak.size(), max_samp);
            const size_t off  = initial_post_peak.size() - take;
            wake_handoff_pcm16.assign(initial_post_peak.begin() + static_cast<std::ptrdiff_t>(off),
                                      initial_post_peak.end());
        }
        wake_handoff_ts_ms = now_ms();
    }

    void append_wake_handoff_pcm16(std::span<const int16_t> pcm16) {
        if (pcm16.empty() || (wake_preroll_ms <= 0 && wake_followup_s <= 0.0f)) return;
        const int eff_ms = std::max(wake_preroll_ms, 4500);
        const size_t max_samp = static_cast<size_t>(std::max(0, eff_ms)) * 16u;
        std::lock_guard<std::mutex> lk(wake_handoff_mu);
        if (wake_handoff_pcm16.size() >= max_samp) return;
        const size_t take = std::min(pcm16.size(), max_samp - wake_handoff_pcm16.size());
        wake_handoff_pcm16.insert(wake_handoff_pcm16.end(), pcm16.begin(), pcm16.begin() + static_cast<std::ptrdiff_t>(take));
        wake_handoff_ts_ms = now_ms();
    }

    // Pre-seed wake-to-STT handoff buffer with already-spoken follow-up or one-breath words so
    // Home Assistant's Wyoming STT receives the full utterance from word 1 with zero clipped onset!
    void seed_wake_handoff_pcm16(
        std::span<const int16_t> pcm16,
        const std::string &      verified_cmd_text = {},
        float                    verified_lp       = -10.0f,
        bool                     has_cmd           = true,
        bool                     includes_wake     = false) {
        if (pcm16.empty()) return;
        const size_t max_samp = static_cast<size_t>(std::max(wake_preroll_ms, 4500)) * 16u;
        std::lock_guard<std::mutex> lk(wake_handoff_mu);
        const size_t take = std::min(pcm16.size(), max_samp);
        const size_t off  = pcm16.size() - take;
        wake_handoff_pcm16.assign(pcm16.begin() + static_cast<std::ptrdiff_t>(off), pcm16.end());
        wake_handoff_text          = verified_cmd_text;
        wake_handoff_text_lp       = verified_lp;
        wake_handoff_has_cmd       = has_cmd || !verified_cmd_text.empty();
        wake_handoff_includes_wake = includes_wake;
        wake_handoff_ts_ms         = now_ms();
    }

    void record_agent_turn(const std::string & text) {
        if (text.empty()) return;
        const int64_t now = now_ms();
        std::lock_guard<std::mutex> lk(last_wake_mu);
        // Merge streamed clauses belonging to the same assistant reply (within 3 s)
        if (!recent_turns.empty() && recent_turns.back().second.is_agent &&
            (now - recent_turns.back().first) <= 3000) {
            recent_turns.back().first = now;
            if (!recent_turns.back().second.text.empty() && recent_turns.back().second.text.back() != ' ') {
                recent_turns.back().second.text.push_back(' ');
            }
            recent_turns.back().second.text += text;
        } else {
            recent_turns.push_back({now, llama_voice::SidechatTurn{"", text, true}});
            while (recent_turns.size() > 6) recent_turns.pop_front();
        }
        // Keep active conversation speaker alive across long TTS replies so HA cont=1 direct :10301
        // follow-up turns inherit the speaker lock even >60 s after the original wake (INC-050).
        if (last_conv_ts_ms > 0 && (now - last_conv_ts_ms) <= 120000LL) {
            last_conv_ts_ms = now;
        }
    }

    void record_conv_speaker_turn(const std::string & spk, const std::vector<float> & emb) {
        if (spk.empty() && emb.empty()) return;
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (!spk.empty() && spk != "unknown") last_conv_speaker_name = spk;
        if (!emb.empty()) last_conv_speaker_emb = emb;
        last_conv_ts_ms = now_ms();
    }

    void record_user_turn(const std::string & speaker, const std::string & text) {
        if (text.empty()) return;
        const int64_t now = now_ms();
        std::lock_guard<std::mutex> lk(last_wake_mu);
        recent_turns.push_back({now, llama_voice::SidechatTurn{speaker.empty() ? "Speaker 1" : speaker, text, false}});
        while (recent_turns.size() > 6) recent_turns.pop_front();
    }

    std::vector<llama_voice::SidechatTurn> get_recent_turns(double max_age_s = 90.0) const {
        const int64_t now = now_ms();
        const int64_t max_age_ms = static_cast<int64_t>(max_age_s * 1000.0);
        std::lock_guard<std::mutex> lk(last_wake_mu);
        std::vector<llama_voice::SidechatTurn> out;
        for (const auto & [ts, turn] : recent_turns) {
            if (now - ts <= max_age_ms) out.push_back(turn);
        }
        return out;
    }

    bool is_followup_window_active(int64_t now, bool playback_on) const {
        if (wake_followup_s <= 0.0f || playback_on) return false;
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_tts_end_ms <= 0 || last_tts_end_ms == followup_consumed_tts_ms) return false;
        if (!last_wake_allows_followup || consecutive_followups >= wake_followup_max_turns) return false;
        // Require a recent explicit user wake (within 120 s) so unsolicited TTS announcements never open follow-up.
        if (last_wake_ms <= 0 || (now - last_wake_ms) > 120000 || last_tts_end_ms < last_wake_ms) return false;
        const int64_t win_ms = static_cast<int64_t>(wake_followup_s * 1000.0f);
        return (now >= last_tts_end_ms + 350) && (now <= last_tts_end_ms + win_ms);
    }

    void consume_followup_window() {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        followup_consumed_tts_ms = last_tts_end_ms;
    }

    bool was_recent_followup_wake(double window_s = 15.0) const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_wake_ms <= 0 || last_wake_source != "followup") return false;
        const double age_s = static_cast<double>(now_ms() - last_wake_ms) / 1000.0;
        return age_s >= -1.0 && age_s <= window_s;
    }

    void update_live_aec_stats(const llama_voice::dsp::AecStats & st) {
        std::lock_guard<std::mutex> lk(aec_stats_mu);
        live_aec_stats = st;
    }

    std::string build_aec_status_json() const {
        llama_voice::dsp::AecStats st{};
        {
            std::lock_guard<std::mutex> lk(aec_stats_mu);
            st = live_aec_stats;
        }
        const int64_t now = now_ms();
        const bool ext_pb    = is_playback_active();
        const bool playing   = playback_ref_ring.is_playing(now) || ext_pb;
        const bool fu_active = is_followup_window_active(now, ext_pb);
        std::ostringstream js;
        js << "{\"aec_enabled\":" << (aec_enabled ? "true" : "false")
           << ",\"post_filter\":" << (aec_cfg.post_filter ? "true" : "false")
           << ",\"is_playing\":" << (playing ? "true" : "false")
           << ",\"delay_locked\":" << (st.delay_locked ? "true" : "false")
           << ",\"detected_delay_ms\":" << st.detected_delay_ms
           << ",\"delay_confidence\":" << st.delay_confidence
           << ",\"delay_updates\":" << st.delay_updates
           << ",\"erle_db\":" << st.erle_db
           << ",\"erle_recent_db\":" << st.erle_recent_db
           << ",\"blocks_processed\":" << st.blocks_processed
           << ",\"shadow_copies\":" << st.shadow_copies
           << ",\"shadow_resets\":" << st.shadow_resets
           << ",\"followup_s\":" << wake_followup_s
           << ",\"followup_active\":" << (fu_active ? "true" : "false")
           << ",\"followup_triggers\":" << followup_triggers.load()
           << ",\"followup_chatter_drops\":" << followup_chatter_drops.load() << "}";
        return js.str();
    }

    std::vector<int16_t> consume_wake_handoff_pcm16(
        int64_t       max_age_ms        = 2200,
        std::string * out_text          = nullptr,
        float *       out_lp            = nullptr,
        bool *        out_has_cmd       = nullptr,
        bool *        out_includes_wake = nullptr) {
        std::lock_guard<std::mutex> lk(wake_handoff_mu);
        std::vector<int16_t> out;
        if (out_text) out_text->clear();
        if (out_lp) *out_lp = -10.0f;
        if (out_has_cmd) *out_has_cmd = false;
        if (out_includes_wake) *out_includes_wake = false;
        if (wake_handoff_pcm16.empty() || wake_handoff_ts_ms <= 0) return out;
        const int64_t age = now_ms() - wake_handoff_ts_ms;
        if (age >= -500 && age <= max_age_ms) {
            out = std::move(wake_handoff_pcm16);
            if (out_text) *out_text = std::move(wake_handoff_text);
            if (out_lp) *out_lp = wake_handoff_text_lp;
            if (out_has_cmd) *out_has_cmd = wake_handoff_has_cmd;
            if (out_includes_wake) *out_includes_wake = wake_handoff_includes_wake;
        }
        wake_handoff_pcm16.clear();
        wake_handoff_text.clear();
        wake_handoff_text_lp       = -10.0f;
        wake_handoff_has_cmd       = false;
        wake_handoff_includes_wake = false;
        wake_handoff_ts_ms         = 0;
        return out;
    }

    static std::vector<int16_t> dedup_preroll_overlap(
        const std::vector<int16_t> & preroll,
        std::span<const int16_t>     first_chunk) {
        if (preroll.size() < 160 || first_chunk.size() < 160) return preroll;
        const size_t max_ol = std::min({preroll.size(), first_chunk.size(), size_t(4800)});
        size_t best_ol = 0;
        double best_corr = 0.88;
        for (size_t ol = 160; ol <= max_ol; ol += 32) {
            const int16_t * a = preroll.data() + (preroll.size() - ol);
            const int16_t * b = first_chunk.data();
            double dot = 0.0, ea = 0.0, eb = 0.0;
            for (size_t i = 0; i < ol; i += 4) {
                const double va = static_cast<double>(a[i]);
                const double vb = static_cast<double>(b[i]);
                dot += va * vb;
                ea  += va * va;
                eb  += vb * vb;
            }
            const double min_e = 14400.0 * static_cast<double>(ol / 4); // RMS > ~120
            if (ea > min_e && eb > min_e) {
                const double corr = dot / std::sqrt(ea * eb);
                if (corr > best_corr) {
                    best_corr = corr;
                    best_ol   = ol;
                }
            }
        }
        if (best_ol == 0) return preroll;
        return std::vector<int16_t>(preroll.begin(), preroll.end() - static_cast<std::ptrdiff_t>(best_ol));
    }

    bool get_recent_wake_state(double window_s, float & out_peak, bool & out_verified_owner) const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_wake_ms <= 0) return false;
        const double age_s = static_cast<double>(now_ms() - last_wake_ms) / 1000.0;
        if (age_s < -1.0 || age_s > window_s) return false;
        out_peak           = last_wake_peak;
        out_verified_owner = last_wake_verified_owner;
        return true;
    }

    bool get_recent_wake_speaker_emb(double window_s, std::vector<float> & out_emb, std::string & out_spk) const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_wake_ms <= 0 || last_wake_speaker_emb.empty()) return false;
        const double age_s = static_cast<double>(now_ms() - last_wake_ms) / 1000.0;
        if (age_s < -1.0 || age_s > window_s) return false;
        out_emb = last_wake_speaker_emb;
        out_spk = last_wake_speaker;
        return true;
    }

    bool get_recent_conv_speaker_emb(double window_s, std::vector<float> & out_emb, std::string & out_spk) const {
        std::lock_guard<std::mutex> lk(last_wake_mu);
        if (last_conv_ts_ms <= 0) return false;
        if (last_conv_speaker_emb.empty() && last_conv_speaker_name.empty()) return false;
        const double age_s = static_cast<double>(now_ms() - last_conv_ts_ms) / 1000.0;
        if (age_s < -1.0 || age_s > window_s) return false;
        out_emb = last_conv_speaker_emb;
        out_spk = last_conv_speaker_name;
        return true;
    }

    // Record the waking speaker's audio clip for lazy speaker-locked VoxLock isolation (0.00 ms wake overhead!).
    // Works for both enrolled household speakers (reuses cached --voxlock-target if present) and arbitrary guests!
    void record_wake_voxlock_ref(
        const std::string &      speaker,
        std::span<const int16_t> pcm16,
        std::span<const float>   clean_16k = {}) {
        if (!wake_voxlock_active()) return;
        std::vector<float> ref;
        // Keep trailing 1.4 s (actual wake phrase) rather than 3.0 s so pre-wake TV/Quran does not pollute
        // cold-boot ephemeral VoxLock references (INC-050).
        constexpr size_t kMaxRefSamp = 22400; // up to 1.4 s @ 16 kHz
        if (clean_16k.size() >= 6400) {
            const size_t off = clean_16k.size() > kMaxRefSamp ? (clean_16k.size() - kMaxRefSamp) : 0;
            ref.assign(clean_16k.begin() + static_cast<std::ptrdiff_t>(off), clean_16k.end());
        } else if (pcm16.size() >= 6400) {
            const size_t off = pcm16.size() > kMaxRefSamp ? (pcm16.size() - kMaxRefSamp) : 0;
            ref.resize(pcm16.size() - off);
            for (size_t i = 0; i < ref.size(); ++i) {
                ref[i] = static_cast<float>(pcm16[off + i]) / 32768.0f;
            }
        }
        std::lock_guard<std::mutex> lk(voxlock_mu);
        wake_voxlock_speaker = speaker;
        wake_voxlock_ref_f32 = std::move(ref);
        wake_voxlock_enr     = {};
        wake_voxlock_ts_ms   = now_ms();
    }

    // Zero-latency snapshot at ASR audio-start so long background-pinned turns NEVER lose their VoxLock lock (INC-050).
    void snapshot_wake_voxlock(
        double                           window_s,
        const std::string &              preferred_spk,
        bool &                           out_has_snap,
        llama_voice::VoxLockEnrollment & out_enr,
        std::vector<float> &             out_ref,
        std::string &                    out_spk) {
        out_has_snap = false;
        out_enr      = {};
        out_ref.clear();
        out_spk.clear();
        if (!wake_voxlock_active()) return;
        std::lock_guard<std::mutex> lk(voxlock_mu);
        // 1) Prefer clean pre-enrolled (--voxlock-target) or auto-cached clean target for preferred_spk
        if (!preferred_spk.empty() && preferred_spk != "unknown") {
            const std::string want = to_lower_ascii(preferred_spk);
            for (const auto & kv : voxlock_enrollments) {
                if (to_lower_ascii(kv.first) == want && kv.second.valid()) {
                    out_enr      = kv.second;
                    out_spk      = kv.first;
                    out_has_snap = true;
                    return;
                }
            }
        }
        // 2) Otherwise snapshot the recent wake enrollment or ephemeral wake audio ref
        if (wake_voxlock_ts_ms <= 0) return;
        const double age_s = static_cast<double>(now_ms() - wake_voxlock_ts_ms) / 1000.0;
        if (age_s < -1.0 || age_s > window_s) return;
        if (wake_voxlock_enr.valid()) {
            out_enr      = wake_voxlock_enr;
            out_spk      = wake_voxlock_speaker.empty() ? "wake_speaker" : wake_voxlock_speaker;
            out_has_snap = true;
            return;
        }
        if (!wake_voxlock_speaker.empty() && wake_voxlock_speaker != "unknown") {
            const std::string want = to_lower_ascii(wake_voxlock_speaker);
            for (const auto & kv : voxlock_enrollments) {
                if (to_lower_ascii(kv.first) == want && kv.second.valid()) {
                    out_enr      = kv.second;
                    out_spk      = kv.first;
                    out_has_snap = true;
                    return;
                }
            }
        }
        if (wake_voxlock_ref_f32.size() >= 6400) {
            out_ref      = wake_voxlock_ref_f32;
            out_spk      = wake_voxlock_speaker.empty() ? "wake_speaker" : wake_voxlock_speaker;
            out_has_snap = true;
        }
    }

    // Resolve a snapshotted VoxLock reference lazily (~30 ms CPU once, 0.00 ms if cached) without expiry.
    bool resolve_voxlock_enrollment(
        llama_voice::VoxLockEnrollment & enr_inout,
        const std::vector<float> &       ref_f32,
        const std::string &              spk_name) {
        if (!wake_voxlock_active()) return false;
        if (enr_inout.valid()) return true;
        std::lock_guard<std::mutex> lk(voxlock_mu);
        if (!spk_name.empty() && spk_name != "unknown") {
            const std::string want = to_lower_ascii(spk_name);
            for (const auto & kv : voxlock_enrollments) {
                if (to_lower_ascii(kv.first) == want && kv.second.valid()) {
                    enr_inout = kv.second;
                    return true;
                }
            }
        }
        if (ref_f32.size() >= 6400) {
            auto enr = voxlock.enroll(ref_f32, 16000, spk_name.empty() ? "wake_speaker" : spk_name);
            if (enr.valid()) {
                enr_inout = enr;
                if (wake_voxlock_speaker == spk_name && !wake_voxlock_enr.valid()) {
                    wake_voxlock_enr = enr;
                }
                return true;
            }
        }
        return false;
    }

    // Auto-cache a pure clean in-memory VoxLock enrollment on the first high-SNR verified turn per enrolled
    // speaker (zero audio saved to disk!) using strictly VAD-trimmed active speech (>= 1.5 s) so silence
    // never weakens ECAPA speaker conditioning and noisy turns never rely on a polluted wake clip (INC-050).
    void maybe_cache_clean_voxlock_target(const std::string & spk_name, std::span<const float> clean_16k) {
        if (!wake_voxlock_active() || spk_name.empty() || spk_name == "unknown" || clean_16k.size() < 24000u) return;
        const std::string want = to_lower_ascii(spk_name);
        {
            std::lock_guard<std::mutex> lk(voxlock_mu);
            for (const auto & kv : voxlock_enrollments) {
                if (to_lower_ascii(kv.first) == want && kv.second.valid()) return; // Already enrolled (manual or cached)
            }
        }
        auto q = llama_voice::SpeakerIdModel::prepare_speech_clip(
            clean_16k, 16000, has_vad() ? &vad : nullptr, vad_threshold, 1.50);
        if (!q.accepted || q.speech_s < 1.50 || q.rms_dbfs < -32.0f || q.active_16k.size() < 24000u) return;
        const size_t take = std::min<size_t>(q.active_16k.size(), 64000u); // 1.5..4.0 s pure dense speech
        std::lock_guard<std::mutex> lk(voxlock_mu);
        for (const auto & kv : voxlock_enrollments) {
            if (to_lower_ascii(kv.first) == want && kv.second.valid()) return;
        }
        auto enr = voxlock.enroll(std::span<const float>(q.active_16k.data(), take), 16000, spk_name);
        if (enr.valid()) {
            const double ems = enr.enroll_ms;
            voxlock_enrollments[spk_name] = std::move(enr);
            std::fprintf(stderr, "[Server] Auto-cached clean VoxLock target for '%s' (%.2fs active speech, %.1f dBFS, %.0f ms, 0 disk)\n",
                         spk_name.c_str(), static_cast<double>(take) / 16000.0, q.rms_dbfs, ems);
        }
    }

    // Retrieve cached pre-enrolled VoxLock target matching the waking speaker (0.00 ms) OR lazily enroll
    // an ephemeral target from the wake utterance (~30 ms CPU, 0 MiB VRAM) on first multi-speaker turn.
    bool get_or_enroll_wake_voxlock(double window_s, llama_voice::VoxLockEnrollment & out_enr, std::string & out_spk) {
        if (!wake_voxlock_active()) return false;
        std::lock_guard<std::mutex> lk(voxlock_mu);
        if (wake_voxlock_ts_ms <= 0) return false;
        const double age_s = static_cast<double>(now_ms() - wake_voxlock_ts_ms) / 1000.0;
        if (age_s < -1.0 || age_s > window_s) return false;
        if (wake_voxlock_enr.valid()) {
            out_enr = wake_voxlock_enr;
            out_spk = wake_voxlock_speaker;
            return true;
        }
        // 1) Reuse pre-enrolled named target if WeSpeaker identified a known speaker
        if (!wake_voxlock_speaker.empty() && wake_voxlock_speaker != "unknown") {
            const std::string want = to_lower_ascii(wake_voxlock_speaker);
            for (const auto & kv : voxlock_enrollments) {
                if (to_lower_ascii(kv.first) == want && kv.second.valid()) {
                    wake_voxlock_enr = kv.second;
                    out_enr          = kv.second;
                    out_spk          = kv.first;
                    return true;
                }
            }
        }
        // 2) Speaker-agnostic ephemeral enrollment from the actual wake utterance (~30 ms CPU)
        if (wake_voxlock_ref_f32.size() >= 6400) {
            auto enr = voxlock.enroll(wake_voxlock_ref_f32, 16000,
                                      wake_voxlock_speaker.empty() ? "wake_speaker" : wake_voxlock_speaker);
            if (enr.valid()) {
                wake_voxlock_enr = enr;
                out_enr          = std::move(enr);
                out_spk          = wake_voxlock_speaker.empty() ? "wake_speaker" : wake_voxlock_speaker;
                return true;
            }
        }
        return false;
    }

    WakeVerifyResult verify_wake_stage2(
        const llama_voice::WakeWordDetection & det,
        std::span<const int16_t>               recent_pcm16,
        bool                                   playback_on,
        std::span<const float>                 precomputed_clean_16k = {}) {
        const auto t0 = std::chrono::steady_clock::now();
        WakeVerifyResult out;

        std::vector<float> audio_f32(recent_pcm16.size());
        for (size_t i = 0; i < recent_pcm16.size(); ++i) {
            audio_f32[i] = static_cast<float>(recent_pcm16[i]) / 32768.0f;
        }

        // Stage 2A: Speaker-ID verification (WeSpeaker ResNet34, ~12-18 ms).
        // On near-miss rescues with precomputed DPDFNet audio already available (0.0 ms), skip the
        // raw pass and run WeSpeaker ONCE on the clean audio below (cuts Stage-2 latency nearly in half).
        bool has_household_profiles = false;
        std::string best_owner_name;
        float       best_owner_cos = -1.0f;
        std::string best_self_name;
        float       best_self_cos  = -1.0f;
        const bool skip_raw_spkid = det.is_nearmiss && precomputed_clean_16k.size() >= 6400;
        if (has_enrolled_speakers() && audio_f32.size() >= 6400 && !skip_raw_spkid) {
            auto q = llama_voice::SpeakerIdModel::prepare_speech_clip(
                audio_f32, 16000, has_vad() ? &vad : nullptr, vad_threshold, 0.35);
            std::span<const float> clip = !q.active_16k.empty()
                ? std::span<const float>(q.active_16k)
                : std::span<const float>(audio_f32);
            std::vector<float> emb;
            {
                std::lock_guard<std::mutex> lk(speaker_id_mutex());
                std::string err;
                if (ensure_speaker_id_loaded_locked(&err)) {
                    auto er = speaker_id.embed(clip, 16000);
                    emb = std::move(er.embedding);
                    if (!emb.empty()) out.speaker_emb = emb;
                    last_activity_ms.store(now_ms());
                }
                for (const auto & p : speaker_id.profiles()) {
                    const bool blocked = is_blocked_speaker_name(p.name);
                    if (!blocked) has_household_profiles = true;
                    if (emb.empty()) continue;
                    const float c_sim = llama_voice::SpeakerIdModel::cosine_similarity(emb, p.centroid);
                    float max_ex = c_sim;
                    for (const auto & ex : p.exemplars) {
                        max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(emb, ex));
                    }
                    const float s = 0.65f * c_sim + 0.35f * max_ex;
                    if (blocked) {
                        if (s > best_self_cos) { best_self_cos = s; best_self_name = p.name; }
                    } else {
                        if (s > best_owner_cos) { best_owner_cos = s; best_owner_name = p.name; }
                    }
                }
            }
        }
        out.speaker     = best_owner_name.empty() ? "unknown" : best_owner_name;
        out.speaker_cos = std::max(0.0f, best_owner_cos);
        out.self_cos    = std::max(0.0f, best_self_cos);

        auto finish = [&](bool accepted, std::string reason, bool verified_owner) {
            out.accepted       = accepted;
            out.reason         = std::move(reason);
            out.verified_owner = verified_owner;
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return out;
        };

        // Hard self-voice block (ALWAYS enforced, even on high wake probability or near-miss!)
        if (!best_self_name.empty() && best_self_cos >= wake_block_min_cos && best_self_cos > best_owner_cos + 0.08f) {
            return finish(false, "self_voice:" + best_self_name, false);
        }

        bool owner_ok = !best_owner_name.empty() && best_owner_cos >= wake_owner_min_cos;
        const bool has_phonetic_stt = has_stt() && !stt_is_whisper && audio_f32.size() >= 6400;

        // Normal (non-nearmiss) fast paths:
        if (!det.is_nearmiss) {
            // Strong Stage-1 wake passes immediately (when not during active external playback).
            // With --wake-verify-strong, enrolled owners still wake in 0 ms while unknown voices
            // get a fast fail-open homophone sanity veto (only rejects confident non-wake English
            // whose keyword-protected acoustic LLR confirms the wake keyword is absent!).
            if (det.probability >= wake_strong_thresh && !playback_on) {
                if (owner_ok || !wake_verify_strong || !has_stt() || stt_is_whisper || audio_f32.size() < 6400) {
                    return finish(true, owner_ok ? "strong+owner" : "strong", owner_ok);
                }
                std::vector<float> strong_clip;
                bool strong_is_raw = false;
                if (precomputed_clean_16k.size() >= 6400) {
                    strong_clip.assign(precomputed_clean_16k.begin(), precomputed_clean_16k.end());
                } else if (dpdfnet.is_loaded()) {
                    strong_clip = dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
                } else if (wake_dpdfnet.is_loaded()) {
                    strong_clip = wake_dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
                } else {
                    strong_clip = audio_f32;
                    strong_is_raw = true;
                }
                try {
                    WakeLlrScore s_llr;
                    std::string s_ph;
                    auto sm = transcribe_and_score_wake_locked(
                        strong_clip, 16000, /*max_tokens=*/16, det.model,
                        wake_llr, &s_llr, &s_ph);
                    out.stt_text    = sm.text;
                    out.stt_logprob = sm.avg_logprob;
                    if (wake_llr && s_llr.ps.avg_logprob > -99.0f) {
                        out.llr_avg        = s_llr.ps.avg_logprob;
                        out.llr_min        = s_llr.ps.min_tok_logprob;
                        out.llr_margin     = s_llr.ps.avg_margin;
                        out.llr_min_margin = s_llr.ps.min_tok_margin;
                        out.llr_key_avg    = s_llr.key_avg_logprob;
                        out.llr_key_min    = s_llr.key_min_logprob;
                        out.llr_key_margin = s_llr.key_avg_margin;
                        out.llr_phrase     = s_ph;
                        out.llr_ms        += s_llr.ps.ms;
                    }
                    const bool stt_is_wake = matches_wake_phrase_stt(det.model, sm.text) ||
                                             matches_wake_phrase_strict_or_custom(det.model, sm.text, wake_custom_phrases);
                    const bool conf_non_wake = !stt_is_wake && !sm.text.empty() && sm.avg_logprob >= -1.10f &&
                                               (!wake_llr || s_llr.key_avg_logprob < -4.20f);
                    const bool absent_keyword = !stt_is_wake && wake_llr &&
                                                s_llr.ps.avg_logprob > -99.0f && s_llr.key_avg_logprob < -6.50f;
                    if (conf_non_wake || absent_keyword) {
                        bool raw_saved = false;
                        if (!strong_is_raw && (stt_is_cohere || estimate_clip_snr_db(audio_f32) >= 10.0f)) {
                            WakeLlrScore r_llr;
                            std::string r_ph;
                            auto rm = transcribe_and_score_wake_locked(
                                audio_f32, 16000, /*max_tokens=*/16, det.model,
                                wake_llr, &r_llr, &r_ph);
                            if (matches_wake_phrase_stt(det.model, rm.text) ||
                                matches_wake_phrase_strict_or_custom(det.model, rm.text, wake_custom_phrases) ||
                                (wake_llr && r_llr.key_avg_logprob >= -4.20f)) {
                                raw_saved = true;
                            } else if (rm.text.empty() || compute_clip_rms(audio_f32) < 0.035f) {
                                auto raw_agc = (audio_f32.size() > 24000)
                                    ? extract_active_speech_crop(audio_f32, 24000)
                                    : audio_f32;
                                apply_stage2_agc(raw_agc);
                                if (raw_agc.size() >= 6400) {
                                    WakeLlrScore ra_llr;
                                    std::string ra_ph;
                                    auto rma = transcribe_and_score_wake_locked(
                                        raw_agc, 16000, /*max_tokens=*/16, det.model,
                                        wake_llr, &ra_llr, &ra_ph);
                                    if (matches_wake_phrase_stt(det.model, rma.text) ||
                                        matches_wake_phrase_strict_or_custom(det.model, rma.text, wake_custom_phrases) ||
                                        (wake_llr && ra_llr.key_avg_logprob >= -4.20f)) {
                                        raw_saved = true;
                                    }
                                }
                            }
                        }
                        if (!raw_saved) {
                            return finish(false, "strong_homophone_veto", false);
                        }
                    }
                } catch (...) {}
                return finish(true, "strong_verified", false);
            }

            // Playback barge-in (or non-STT fallback): enrolled household speaker passes immediately.
            // Weak non-playback owner wakes (< wake_strong_thresh) MUST run Stage-2 phonetic STT/LLR
            // confirmation so owner room/call homophones ("jealous", etc.) cannot trigger false wakes.
            if (llama_voice::allow_owner_wake_without_phonetic_confirm(
                    det.probability, wake_strong_thresh, owner_ok, playback_on, has_phonetic_stt)) {
                return finish(true, playback_on ? "playback+owner" : "owner", true);
            }
        }

        // Noisy / far-field / playback fallback: reuse already-computed always-on DPDFNet(+AGC) rolling buffer
        // (0.0 ms!) if available, otherwise run isolated CPU DPDFNet on the wake clip (~35 ms, 0 GPU contention)!
        std::vector<float> clean_wake_f32;
        if (precomputed_clean_16k.size() >= 6400) {
            clean_wake_f32.assign(precomputed_clean_16k.begin(), precomputed_clean_16k.end());
        } else if (dpdfnet.is_loaded() && audio_f32.size() >= 6400) {
            clean_wake_f32 = dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
        } else if (wake_dpdfnet.is_loaded() && audio_f32.size() >= 6400) {
            clean_wake_f32 = wake_dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
        }
        if (clean_wake_f32.size() >= 6400) {
            if (has_enrolled_speakers()) {
                auto qc = llama_voice::SpeakerIdModel::prepare_speech_clip(
                    clean_wake_f32, 16000, has_vad() ? &vad : nullptr, vad_threshold, 0.35);
                std::span<const float> cclip = !qc.active_16k.empty()
                    ? std::span<const float>(qc.active_16k)
                    : std::span<const float>(clean_wake_f32);
                std::vector<float> cemb;
                {
                    std::lock_guard<std::mutex> lk(speaker_id_mutex());
                    std::string err;
                    if (ensure_speaker_id_loaded_locked(&err)) {
                        auto er = speaker_id.embed(cclip, 16000);
                        cemb = std::move(er.embedding);
                        if (!cemb.empty()) out.speaker_emb = cemb;
                        last_activity_ms.store(now_ms());
                    }
                    for (const auto & p : speaker_id.profiles()) {
                        const bool blocked = is_blocked_speaker_name(p.name);
                        if (!blocked) has_household_profiles = true;
                        if (cemb.empty()) continue;
                        const float c_sim = llama_voice::SpeakerIdModel::cosine_similarity(cemb, p.centroid);
                        float max_ex = c_sim;
                        for (const auto & ex : p.exemplars) {
                            max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(cemb, ex));
                        }
                        const float s = 0.65f * c_sim + 0.35f * max_ex;
                        if (blocked) {
                            if (s > best_self_cos) { best_self_cos = s; best_self_name = p.name; }
                        } else {
                            if (s > best_owner_cos) { best_owner_cos = s; best_owner_name = p.name; }
                        }
                    }
                }
                out.speaker     = best_owner_name.empty() ? "unknown" : best_owner_name;
                out.speaker_cos = std::max(0.0f, best_owner_cos);
                out.self_cos    = std::max(0.0f, best_self_cos);
                if (!best_self_name.empty() && best_self_cos >= wake_block_min_cos && best_self_cos > best_owner_cos + 0.08f) {
                    return finish(false, "self_voice_clean:" + best_self_name, false);
                }
                owner_ok = !best_owner_name.empty() && best_owner_cos >= wake_owner_min_cos;
                if (!det.is_nearmiss &&
                    llama_voice::allow_owner_wake_without_phonetic_confirm(
                        det.probability, wake_strong_thresh, owner_ok, playback_on, has_phonetic_stt)) {
                    return finish(true, playback_on ? "playback+owner_clean" : "owner_clean", true);
                }
            }
        }

        // 100% Speaker-Agnostic Phonetic Near-Miss & Noisy-Wake Rescue:
        // NEVER cheats with enrolled owner voice; combines Moonshine phonetic confirmation with
        // Neyman-Pearson 3-axis cached acoustic LLR (avg_logprob, min_tok_logprob, avg_margin),
        // active-speech peak focus crop, clean-room raw fallback, and Pass-2 DPDFNet8+AGC cascade.
        float best_llr_joint = -200.0f;
        auto record_llr = [&](const WakeLlrScore & ws, const std::string & ph) {
            const float j = wake_llr_joint_score(ws);
            if (j > best_llr_joint) {
                best_llr_joint     = j;
                out.llr_avg        = ws.ps.avg_logprob;
                out.llr_min        = ws.ps.min_tok_logprob;
                out.llr_margin     = ws.ps.avg_margin;
                out.llr_min_margin = ws.ps.min_tok_margin;
                out.llr_key_avg    = ws.key_avg_logprob;
                out.llr_key_min    = ws.key_min_logprob;
                out.llr_key_margin = ws.key_avg_margin;
                out.llr_phrase     = ph;
            }
            out.llr_ms += ws.ps.ms;
        };
        const float raw_snr_db = estimate_clip_snr_db(audio_f32);
        const bool  is_noisy_clip = (raw_snr_db < 10.0f);
        // Keyword-protected 3-axis Neyman-Pearson LLR gates + 2-sensor Bayes fusion:
        // Requires BOTH full-phrase acoustic match AND distinctive keyword-token match (zero "Hey"/","
        // greeting dilution that otherwise inflates homophones like "Hey Harvey" / "Hey Harris"!).
        auto llr_pass_stage1 = [&](const WakeLlrScore & ws) -> bool {
            if (!wake_llr || !stt_has_llr()) return false;
            if (ws.ps.avg_logprob >= -3.35f && ws.ps.min_tok_logprob >= -8.00f && ws.ps.avg_margin >= -2.55f &&
                ws.key_avg_logprob >= -3.70f && ws.key_avg_margin >= -3.00f) return true;
            if (is_noisy_clip && det.probability >= 0.32f &&
                ws.ps.avg_logprob >= -3.40f && ws.ps.min_tok_logprob >= -9.60f && ws.ps.avg_margin >= -2.60f &&
                ws.key_avg_logprob >= -3.70f && ws.key_min_logprob >= -8.00f && ws.key_avg_margin >= -3.00f) return true;
            return false;
        };
        auto llr_pass_nearmiss = [&](const WakeLlrScore & ws) -> bool {
            if (!wake_llr || !stt_has_llr()) return false;
            if (ws.ps.avg_logprob >= -3.20f && ws.ps.min_tok_logprob >= -7.80f && ws.ps.avg_margin >= -2.50f &&
                ws.key_avg_logprob >= -3.70f && ws.key_avg_margin >= -3.00f) return true;
            if (is_noisy_clip && det.probability >= 0.32f &&
                ws.ps.avg_logprob >= -3.30f && ws.ps.min_tok_logprob >= -9.50f && ws.ps.avg_margin >= -2.55f &&
                ws.key_avg_logprob >= -3.70f && ws.key_min_logprob >= -8.00f && ws.key_avg_margin >= -3.00f) return true;
            return false;
        };
        static const bool allow_cascade2 = []() {
            const char * ev = std::getenv("GGML_ARIFI_WAKE_CASCADE2");
            return !(ev && ev[0] == '0');
        }();
        static const bool allow_floor_recover = []() {
            const char * ev = std::getenv("GGML_ARIFI_WAKE_FLOOR_RECOVER");
            return !(ev && ev[0] == '0');
        }();

        // When --wake-verify-strong is enabled, never allow Pass-2 / floor-recovery openWakeWord peaks
        // to bypass STT + LLR verification on weak wakes (blocks meeting and owner conversation homophones).
        const bool block_oww_bypass = wake_verify_strong && has_stt() && !stt_is_whisper;

        // Stage-2 pure-physics noisy over-suppression recovery (0% idle CPU, 0 VRAM):
        // Only invoked AFTER Pass-1 100%-wet DPDFNet8 failed AND estimate_clip_snr_db(raw) < 10 dB.
        // Re-denoises with a 15 dB STFT attenuation floor + SpeechGatedAgc so harsh -3/-6 dB fan
        // cannot collapse unvoiced consonants (/h/, /s/, /v/) into "" / "Thank you." hallucinations.
        auto try_noisy_stage2_recovery = [&](
            const std::string & model_nm,
            std::span<const float> raw_f32,
            int max_toks,
            float min_lp,
            bool strict_stt,
            auto && llr_gate_fn,
            auto && rec_llr_fn,
            const char * tag_prefix,
            std::string & out_reason) -> bool {
            if (!allow_floor_recover || !is_noisy_clip || raw_f32.size() < 4800) return false;
            const llama_voice::DpdfNetModel * dp_m = dpdfnet.is_loaded()
                ? &dpdfnet
                : (wake_dpdfnet.is_loaded() ? &wake_dpdfnet : nullptr);
            if (!dp_m || dp_m->config().sample_rate != 16000) return false;

            auto eval_floor_clip = [&](const std::vector<float> & c_audio, const char * fl_tag, bool run_oww) -> bool {
                if (c_audio.size() < 4800) return false;
                if (run_oww && !block_oww_bypass && wake.is_loaded()) {
                    std::vector<int16_t> pcm(c_audio.size() + 8000, 0);
                    for (size_t i = 0; i < c_audio.size(); ++i) {
                        pcm[i] = static_cast<int16_t>(std::lround(std::clamp(c_audio[i], -1.0f, 1.0f) * 32767.0f));
                    }
                    const float pk = wake.scan_clip_peak(model_nm, pcm, /*with_room_noise_filter=*/false);
                    if (pk >= std::max(wake_strong_thresh, 0.72f)) {
                        out_reason = std::string(tag_prefix) + "_" + fl_tag + "_oww";
                        return true;
                    }
                }
                auto test_window = [&](std::span<const float> win, const char * w_sfx) -> bool {
                    if (win.size() < 4800) return false;
                    WakeLlrScore llr_r;
                    std::string llr_r_ph;
                    auto mr = transcribe_and_score_wake_locked(
                        win, 16000, max_toks, model_nm,
                        wake_llr && stt_has_llr(), &llr_r, &llr_r_ph);
                    if (wake_llr && stt_has_llr() && llr_r.ps.avg_logprob > -99.0f) {
                        rec_llr_fn(llr_r, llr_r_ph);
                    }
                    const bool stt_hit = strict_stt
                        ? matches_wake_phrase_strict_or_custom(model_nm, mr.text, wake_custom_phrases)
                        : matches_wake_phrase_stt(model_nm, mr.text);
                    if (stt_hit && (stt_is_whisper || mr.avg_logprob >= min_lp)) {
                        out.stt_text    = mr.text;
                        out.stt_logprob = mr.avg_logprob;
                        out_reason      = std::string(tag_prefix) + "_" + fl_tag + w_sfx + "_stt";
                        return true;
                    }
                    if (llr_gate_fn(llr_r)) {
                        out.stt_text    = mr.text;
                        out.stt_logprob = mr.avg_logprob;
                        out_reason      = std::string(tag_prefix) + "_" + fl_tag + w_sfx + "_llr";
                        return true;
                    }
                    return false;
                };
                auto win = (c_audio.size() > 28000) ? extract_active_speech_crop(c_audio, 28000) : c_audio;
                if (test_window(win.size() >= 4800 ? std::span<const float>(win) : std::span<const float>(c_audio), "")) {
                    return true;
                }
                // Tight 1.1 s (17,600 samples) active-speech crop zooms onto the ~0.8 s wake word
                // so surrounding -3/-6 dB residual fan noise cannot dilute Moonshine cross-attention!
                if (c_audio.size() > 19200) {
                    size_t rms_start = 0;
                    auto crop11 = extract_active_speech_crop(c_audio, 17600, &rms_start);
                    if (test_window(crop11, "_c11")) return true;
                    size_t vad_start = 0;
                    auto crop11_v = extract_vad_speech_crop(c_audio, 17600, &vad, &vad_start);
                    const size_t diff = (vad_start > rms_start) ? (vad_start - rms_start) : (rms_start - vad_start);
                    if (!crop11_v.empty() && diff >= 1600) {
                        if (test_window(crop11_v, "_v11")) return true;
                    }
                }
                return false;
            };

            auto clean_f = dp_m->denoise(raw_f32, 16000, /*attn_limit_db=*/15.0f);
            if (clean_f.size() >= 4800) {
                apply_stage2_agc(clean_f);
                if (eval_floor_clip(clean_f, "floor15", true)) return true;
            }
            // Extreme harsh noise (< 4 dB SNR, e.g. -3/-6 dB range hood): try gentler 12 dB STFT gain floor
            // to preserve weak unvoiced consonants (/h/, /s/, /v/) before final rejection.
            if (raw_snr_db < 4.0f) {
                auto clean12 = dp_m->denoise(raw_f32, 16000, /*attn_limit_db=*/12.0f);
                if (clean12.size() >= 4800) {
                    apply_stage2_agc(clean12);
                    if (eval_floor_clip(clean12, "floor12", false)) return true;
                }
            }
            return false;
        };

        if (det.is_nearmiss) {
            if (playback_on && !aec_enabled) {
                return finish(false, "nearmiss_playback", false);
            }
            if (!has_stt() || audio_f32.size() < 6400) {
                return finish(false, "nearmiss_no_stt", false);
            }
            try {
                const auto & stt_clip = !clean_wake_f32.empty() ? clean_wake_f32 : audio_f32;
                WakeLlrScore llr_sc;
                std::string llr_ph;
                auto mres = transcribe_and_score_wake_locked(
                    stt_clip, 16000, /*max_tokens=*/16, det.model,
                    wake_llr && stt_has_llr(), &llr_sc, &llr_ph);
                out.stt_text    = mres.text;
                out.stt_logprob = mres.avg_logprob;
                if (wake_llr && stt_has_llr() && llr_sc.ps.avg_logprob > -99.0f) {
                    record_llr(llr_sc, llr_ph);
                }
                if (matches_wake_phrase_strict_or_custom(det.model, mres.text, wake_custom_phrases)) {
                    const float min_lp = wake_nearmiss_min_logprob;
                    const bool conf_ok = stt_is_whisper || (mres.avg_logprob >= min_lp);
                    if (conf_ok) {
                        return finish(true,
                                      !clean_wake_f32.empty() ? "nearmiss_stt_rescue_clean" : "nearmiss_stt_rescue",
                                      owner_ok);
                    }
                    // Fall through to LLR / active crop / Stage-2 recovery rather than discarding a low-conf hit!
                }
                if (llr_pass_nearmiss(llr_sc)) {
                    return finish(true, "nearmiss_llr_rescue", owner_ok);
                }
                // Focused 1.5 s active-speech peak crop when 2.5 s ring buffer caused <EOS>/noise dilution
                if (stt_clip.size() > 24000) {
                    auto crop = extract_active_speech_crop(stt_clip, 24000);
                    if (crop.size() >= 6400) {
                        WakeLlrScore llr_cr;
                        std::string llr_cr_ph;
                        auto mcr = transcribe_and_score_wake_locked(
                            crop, 16000, /*max_tokens=*/16, det.model,
                            wake_llr && stt_has_llr(), &llr_cr, &llr_cr_ph);
                        if (wake_llr && stt_has_llr() && llr_cr.ps.avg_logprob > -99.0f) {
                            record_llr(llr_cr, llr_cr_ph);
                        }
                        if (matches_wake_phrase_strict_or_custom(det.model, mcr.text, wake_custom_phrases) &&
                            (stt_is_whisper || mcr.avg_logprob >= wake_nearmiss_min_logprob)) {
                            out.stt_text    = mcr.text;
                            out.stt_logprob = mcr.avg_logprob;
                            return finish(true, "nearmiss_stt_crop", owner_ok);
                        }
                        if (llr_pass_nearmiss(llr_cr)) {
                            out.stt_text    = mcr.text;
                            out.stt_logprob = mcr.avg_logprob;
                            return finish(true, "nearmiss_llr_crop", owner_ok);
                        }
                    }
                }
                // Raw fallback: clean rooms (100% wet DPDFNet softened consonants) OR noise-trained Cohere Conformer
                if (!clean_wake_f32.empty() && (stt_is_cohere || estimate_clip_snr_db(audio_f32) >= 10.0f)) {
                    WakeLlrScore llr_raw;
                    std::string llr_raw_ph;
                    auto mraw = transcribe_and_score_wake_locked(
                        audio_f32, 16000, /*max_tokens=*/16, det.model,
                        wake_llr && stt_has_llr(), &llr_raw, &llr_raw_ph);
                    if (wake_llr && stt_has_llr() && llr_raw.ps.avg_logprob > -99.0f) {
                        record_llr(llr_raw, llr_raw_ph);
                    }
                    if (matches_wake_phrase_strict_or_custom(det.model, mraw.text, wake_custom_phrases) &&
                        (stt_is_whisper || mraw.avg_logprob >= wake_nearmiss_min_logprob)) {
                        out.stt_text    = mraw.text;
                        out.stt_logprob = mraw.avg_logprob;
                        return finish(true, "nearmiss_stt_raw", owner_ok);
                    }
                    if (llr_pass_nearmiss(llr_raw)) {
                        out.stt_text    = mraw.text;
                        out.stt_logprob = mraw.avg_logprob;
                        return finish(true, "nearmiss_llr_raw", owner_ok);
                    }
                    // Far-field quiet raw AGC retry: lifts -34 dBFS kitchen voice for Cohere while still
                    // enforcing strict phonetic wake confirmation (0% homophone/TV loosening).
                    if (mraw.text.empty() || compute_clip_rms(audio_f32) < 0.035f) {
                        auto raw_agc = (audio_f32.size() > 24000)
                            ? extract_active_speech_crop(audio_f32, 24000)
                            : audio_f32;
                        apply_stage2_agc(raw_agc);
                        if (raw_agc.size() >= 6400) {
                            WakeLlrScore llr_ra;
                            std::string llr_ra_ph;
                            auto mra = transcribe_and_score_wake_locked(
                                raw_agc, 16000, /*max_tokens=*/16, det.model,
                                wake_llr && stt_has_llr(), &llr_ra, &llr_ra_ph);
                            if (wake_llr && stt_has_llr() && llr_ra.ps.avg_logprob > -99.0f) {
                                record_llr(llr_ra, llr_ra_ph);
                            }
                            if (matches_wake_phrase_strict_or_custom(det.model, mra.text, wake_custom_phrases) &&
                                (stt_is_whisper || mra.avg_logprob >= wake_nearmiss_min_logprob)) {
                                out.stt_text    = mra.text;
                                out.stt_logprob = mra.avg_logprob;
                                return finish(true, "nearmiss_stt_raw_agc", owner_ok);
                            }
                            if (llr_pass_nearmiss(llr_ra)) {
                                out.stt_text    = mra.text;
                                out.stt_logprob = mra.avg_logprob;
                                return finish(true, "nearmiss_llr_raw_agc", owner_ok);
                            }
                        }
                    }
                }
                // Stage-2 Pass-2 DPDFNet8 + AGC Cascade ONLY on noisy clips (SNR < 10 dB; never re-denoise clean rooms!)
                if (allow_cascade2 && is_noisy_clip && !clean_wake_f32.empty() && det.probability >= 0.18f && wake.is_loaded()) {
                    const llama_voice::DpdfNetModel * dp_m = dpdfnet.is_loaded()
                        ? &dpdfnet
                        : (wake_dpdfnet.is_loaded() ? &wake_dpdfnet : nullptr);
                    if (dp_m && dp_m->config().sample_rate == 16000) {
                        auto clean2 = dp_m->denoise(clean_wake_f32, 16000);
                        apply_stage2_agc(clean2);
                        if (clean2.size() >= 6400) {
                            std::vector<int16_t> c2_pcm(clean2.size() + 8000, 0);
                            for (size_t i = 0; i < clean2.size(); ++i) {
                                c2_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(clean2[i], -1.0f, 1.0f) * 32767.0f));
                            }
                            const float pk2 = wake.scan_clip_peak(det.model, c2_pcm, /*with_room_noise_filter=*/false);
                            if (!block_oww_bypass && pk2 >= std::max(wake_strong_thresh, 0.68f)) {
                                return finish(true, "nearmiss_cascade2_strong", owner_ok);
                            }
                            if (pk2 >= 0.25f) {
                                WakeLlrScore llr_c2;
                                std::string llr_c2_ph;
                                auto mc2 = transcribe_and_score_wake_locked(
                                    clean2, 16000, /*max_tokens=*/16, det.model,
                                    wake_llr && stt_has_llr(), &llr_c2, &llr_c2_ph);
                                if (wake_llr && stt_has_llr() && llr_c2.ps.avg_logprob > -99.0f) {
                                    record_llr(llr_c2, llr_c2_ph);
                                }
                                if (matches_wake_phrase_strict_or_custom(det.model, mc2.text, wake_custom_phrases) &&
                                    (stt_is_whisper || mc2.avg_logprob >= wake_nearmiss_min_logprob)) {
                                    out.stt_text    = mc2.text;
                                    out.stt_logprob = mc2.avg_logprob;
                                    return finish(true, "nearmiss_cascade2_stt", owner_ok);
                                }
                                if (llr_pass_nearmiss(llr_c2)) {
                                    out.stt_text    = mc2.text;
                                    out.stt_logprob = mc2.avg_logprob;
                                    return finish(true, "nearmiss_cascade2_llr", owner_ok);
                                }
                            }
                        }
                    }
                }
                {
                    std::string r_rec;
                    if (try_noisy_stage2_recovery(det.model, audio_f32, /*max_toks=*/16, wake_nearmiss_min_logprob,
                                                  /*strict_stt=*/true, llr_pass_nearmiss, record_llr, "nearmiss", r_rec)) {
                        return finish(true, std::move(r_rec), owner_ok);
                    }
                }
                return finish(false, "nearmiss_stt_mismatch", false);
            } catch (...) {
                return finish(false, "nearmiss_stt_error", false);
            }
        }

        // During external speaker playback, reject non-owner wakes to prevent echo/self loops
        if (playback_on) {
            return finish(false, "playback_non_owner", false);
        }

        // Weak wake (owner or guest / phone / TV / call):
        // require Stage-2 phonetic wake confirmation (greedy STT OR ~4ms cached GPU acoustic LLR).
        if (has_stt() && audio_f32.size() >= 6400) {
            try {
                const auto & stt_clip = !clean_wake_f32.empty() ? clean_wake_f32 : audio_f32;
                WakeLlrScore llr_sc;
                std::string llr_ph;
                auto mres = transcribe_and_score_wake_locked(
                    stt_clip, 16000, /*max_tokens=*/16, det.model,
                    wake_llr && stt_has_llr(), &llr_sc, &llr_ph);
                out.stt_text    = mres.text;
                out.stt_logprob = mres.avg_logprob;
                if (wake_llr && stt_has_llr() && llr_sc.ps.avg_logprob > -99.0f) {
                    record_llr(llr_sc, llr_ph);
                }
                if (matches_wake_phrase_stt(det.model, mres.text) && mres.avg_logprob >= -1.15f) {
                    return finish(true, !clean_wake_f32.empty() ? "stt_confirm_clean" : "stt_confirm", owner_ok);
                }
                if (llr_pass_stage1(llr_sc)) {
                    return finish(true, "stt_llr_confirm", owner_ok);
                }
                // Focused 1.5 s active-speech peak crop when 2.5 s buffer diluted Moonshine attention
                if (stt_clip.size() > 24000) {
                    auto crop = extract_active_speech_crop(stt_clip, 24000);
                    if (crop.size() >= 6400) {
                        WakeLlrScore llr_cr;
                        std::string llr_cr_ph;
                        auto mcr = transcribe_and_score_wake_locked(
                            crop, 16000, /*max_tokens=*/16, det.model,
                            wake_llr && stt_has_llr(), &llr_cr, &llr_cr_ph);
                        if (wake_llr && stt_has_llr() && llr_cr.ps.avg_logprob > -99.0f) {
                            record_llr(llr_cr, llr_cr_ph);
                        }
                        if (matches_wake_phrase_stt(det.model, mcr.text) && mcr.avg_logprob >= -1.15f) {
                            out.stt_text    = mcr.text;
                            out.stt_logprob = mcr.avg_logprob;
                            return finish(true, "stt_confirm_crop", owner_ok);
                        }
                        if (llr_pass_stage1(llr_cr)) {
                            out.stt_text    = mcr.text;
                            out.stt_logprob = mcr.avg_logprob;
                            return finish(true, "stt_llr_crop", owner_ok);
                        }
                    }
                }
                // Dual-clip fallback ONLY on Stage-1 openWakeWord hits (!is_nearmiss) where 100% wet
                // DPDFNet may have over-suppressed an unvoiced consonant or far-field voice: retry on raw (+AGC if quiet).
                if (!clean_wake_f32.empty() && det.probability >= 0.25f) {
                    WakeLlrScore llr_raw;
                    std::string llr_raw_ph;
                    auto mraw = transcribe_and_score_wake_locked(
                        audio_f32, 16000, /*max_tokens=*/16, det.model,
                        wake_llr && stt_has_llr(), &llr_raw, &llr_raw_ph);
                    if (wake_llr && stt_has_llr() && llr_raw.ps.avg_logprob > -99.0f) {
                        record_llr(llr_raw, llr_raw_ph);
                    }
                    if (matches_wake_phrase_stt(det.model, mraw.text) && mraw.avg_logprob >= -1.00f) {
                        out.stt_text    = mraw.text;
                        out.stt_logprob = mraw.avg_logprob;
                        return finish(true, "stt_confirm_raw", owner_ok);
                    }
                    if (llr_pass_stage1(llr_raw)) {
                        out.stt_text    = mraw.text;
                        out.stt_logprob = mraw.avg_logprob;
                        return finish(true, "stt_llr_confirm_raw", owner_ok);
                    }
                    if (mraw.text.empty() || compute_clip_rms(audio_f32) < 0.035f) {
                        auto raw_agc = (audio_f32.size() > 24000)
                            ? extract_active_speech_crop(audio_f32, 24000)
                            : audio_f32;
                        apply_stage2_agc(raw_agc);
                        if (raw_agc.size() >= 6400) {
                            WakeLlrScore llr_ra;
                            std::string llr_ra_ph;
                            auto mra = transcribe_and_score_wake_locked(
                                raw_agc, 16000, /*max_tokens=*/16, det.model,
                                wake_llr && stt_has_llr(), &llr_ra, &llr_ra_ph);
                            if (wake_llr && stt_has_llr() && llr_ra.ps.avg_logprob > -99.0f) {
                                record_llr(llr_ra, llr_ra_ph);
                            }
                            if (matches_wake_phrase_stt(det.model, mra.text) && mra.avg_logprob >= -1.00f) {
                                out.stt_text    = mra.text;
                                out.stt_logprob = mra.avg_logprob;
                                return finish(true, "stt_confirm_raw_agc", owner_ok);
                            }
                            if (llr_pass_stage1(llr_ra)) {
                                out.stt_text    = mra.text;
                                out.stt_logprob = mra.avg_logprob;
                                return finish(true, "stt_llr_confirm_raw_agc", owner_ok);
                            }
                        }
                    }
                }
                // Stage-2 Pass-2 DPDFNet8 + AGC Acoustic-Cascade Rescue ONLY on noisy clips (SNR < 10 dB; 0% idle CPU, 0 VRAM):
                if (allow_cascade2 && is_noisy_clip && !clean_wake_f32.empty() && det.probability >= 0.27f && wake.is_loaded()) {
                    const llama_voice::DpdfNetModel * dp_m = dpdfnet.is_loaded()
                        ? &dpdfnet
                        : (wake_dpdfnet.is_loaded() ? &wake_dpdfnet : nullptr);
                    if (dp_m && dp_m->config().sample_rate == 16000) {
                        auto clean2 = dp_m->denoise(clean_wake_f32, 16000);
                        apply_stage2_agc(clean2);
                        if (clean2.size() >= 6400) {
                            std::vector<int16_t> c2_pcm(clean2.size() + 8000, 0);
                            for (size_t i = 0; i < clean2.size(); ++i) {
                                c2_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(clean2[i], -1.0f, 1.0f) * 32767.0f));
                            }
                            const float pk2 = wake.scan_clip_peak(det.model, c2_pcm, /*with_room_noise_filter=*/false);
                            const float strong2 = std::max(wake_strong_thresh, 0.65f);
                            if (!block_oww_bypass && pk2 >= strong2) {
                                return finish(true, "cascade2_strong", owner_ok);
                            }
                            if (pk2 >= 0.30f) {
                                WakeLlrScore llr_c2;
                                std::string llr_c2_ph;
                                auto mc2 = transcribe_and_score_wake_locked(
                                    clean2, 16000, /*max_tokens=*/16, det.model,
                                    wake_llr && stt_has_llr(), &llr_c2, &llr_c2_ph);
                                if (wake_llr && stt_has_llr() && llr_c2.ps.avg_logprob > -99.0f) {
                                    record_llr(llr_c2, llr_c2_ph);
                                }
                                if (matches_wake_phrase_stt(det.model, mc2.text) && mc2.avg_logprob >= -1.10f) {
                                    out.stt_text    = mc2.text;
                                    out.stt_logprob = mc2.avg_logprob;
                                    return finish(true, "cascade2_stt", owner_ok);
                                }
                                if (llr_pass_stage1(llr_c2)) {
                                    out.stt_text    = mc2.text;
                                    out.stt_logprob = mc2.avg_logprob;
                                    return finish(true, "cascade2_llr", owner_ok);
                                }
                            }
                        }
                    }
                }
                {
                    std::string r_rec;
                    if (try_noisy_stage2_recovery(det.model, audio_f32, /*max_toks=*/16, -1.10f,
                                                  /*strict_stt=*/false, llr_pass_stage1, record_llr, "stage1", r_rec)) {
                        return finish(true, std::move(r_rec), owner_ok);
                    }
                }
                return finish(false, "stt_mismatch", false);
            } catch (...) {
                if (owner_ok) return finish(true, "stt_error_owner", true);
                if (!has_household_profiles) return finish(true, "stt_error_open", false);
                return finish(false, "stt_error_non_owner", false);
            }
        }

        if (has_household_profiles) {
            return finish(false, "non_owner", false);
        }
        return finish(true, "unverified", false);
    }

    // 100% Speaker-Agnostic Smart Zero-Wake Follow-Up Verifier:
    // Called during the post-TTS follow-up window when Silero VAD detects human speech.
    // Blocks self-echo (*_self), runs Moonshine (~40 ms), and gates through Multi-Turn Sidechat
    // with Jarvis's actual last reply so genuine follow-ups pass while TV/side chatter is dropped silently!
    WakeVerifyResult verify_followup_speech(
        std::span<const int16_t> pcm16,
        std::span<const float>   clean_16k = {}) {
        const auto t0 = std::chrono::steady_clock::now();
        WakeVerifyResult out;
        out.accepted = false;
        out.speaker  = "unknown";
        auto finish = [&](bool accepted, std::string reason, bool verified_owner) {
            out.accepted       = accepted;
            out.reason         = std::move(reason);
            out.verified_owner = verified_owner;
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return out;
        };

        std::vector<float> audio_f32;
        if (clean_16k.size() >= 4800) {
            audio_f32.assign(clean_16k.begin(), clean_16k.end());
        } else {
            audio_f32.resize(pcm16.size());
            for (size_t i = 0; i < pcm16.size(); ++i) audio_f32[i] = static_cast<float>(pcm16[i]) / 32768.0f;
            if (dpdfnet.is_loaded() && audio_f32.size() >= 4800) {
                audio_f32 = dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
            } else if (wake_dpdfnet.is_loaded() && audio_f32.size() >= 4800) {
                audio_f32 = wake_dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
            }
        }
        if (audio_f32.size() < 4800 || !has_stt()) {
            return finish(false, "followup_short_or_no_stt", false);
        }

        bool owner_ok = false;
        std::string spk_label = "Speaker 1";
        std::vector<float> utt_emb;
        const bool have_spkid = has_enrolled_speakers() || speaker_id.is_loaded() || !speaker_id_path.empty();
        if (have_spkid) {
            bool spk_blocked = false;
            llama_voice::SpeakerMatch sm;
            if (identify_utterance_speaker_locked(audio_f32, 16000, sm, &spk_blocked, &utt_emb)) {
                owner_ok        = true;
                out.speaker     = sm.name;
                out.speaker_cos = sm.score;
                spk_label       = sm.name;
            } else if (spk_blocked) {
                out.self_cos = sm.score;
                return finish(false, "followup_self_voice:" + sm.name, false);
            } else {
                out.speaker_cos = sm.score;
            }
            out.speaker_emb = utt_emb;
        }

        // Speaker-agnostic follow-up lock: only the person who woke Jarvis (enrolled owner OR
        // same guest speaker via WeSpeaker cosine >= 0.30) can trigger zero-wake follow-up.
        // Stops Zoom/meeting/TV voices from hijacking the post-TTS follow-up window!
        static const bool allow_followup_spk_lock = []() {
            const char * ev = std::getenv("GGML_ARIFI_FOLLOWUP_SPK_LOCK");
            return !(ev && ev[0] == '0');
        }();
        if (allow_followup_spk_lock && have_spkid) {
            bool wake_was_owner = false;
            std::vector<float> wake_emb;
            {
                std::lock_guard<std::mutex> lk(last_wake_mu);
                wake_was_owner = last_wake_verified_owner;
                wake_emb       = last_wake_speaker_emb;
            }
            float wake_cos = -1.0f;
            if (!utt_emb.empty() && !wake_emb.empty()) {
                wake_cos = llama_voice::SpeakerIdModel::cosine_similarity(utt_emb, wake_emb);
                out.wake_speaker_cos = std::max(0.0f, wake_cos);
            }
            constexpr float kFollowupMinWakeCos = 0.30f;
            if (wake_was_owner) {
                if (!owner_ok && wake_cos < kFollowupMinWakeCos) {
                    return finish(false, "followup_non_owner", false);
                }
            } else if (!wake_emb.empty()) {
                if (!owner_ok && wake_cos < kFollowupMinWakeCos) {
                    return finish(false, "followup_speaker_mismatch", false);
                }
            } else if (has_enrolled_speakers() && !owner_ok) {
                return finish(false, "followup_non_owner", false);
            }
        }

        try {
            auto mres = transcribe_locked(audio_f32, 16000, /*max_tokens=*/24, /*use_context=*/false);
            out.stt_text    = mres.text;
            out.stt_logprob = mres.avg_logprob;
            const std::string norm = transcript_rules.normalize(mres.text);
            if (norm.empty() || (!stt_is_whisper && mres.avg_logprob < -1.15f)) {
                return finish(false, "followup_low_conf", false);
            }
            if (chatter_gate) {
                llama_voice::ChatterGateContext gctx;
                gctx.in_followup_window = true;
                gctx.speaker            = spk_label;
                gctx.over_agent         = 0;
                gctx.asr_has_confidence = !stt_is_whisper && !mres.tokens.empty();
                gctx.asr_avg_logprob    = mres.avg_logprob;
                gctx.history            = get_recent_turns(90.0);
                auto [kept, note] = chatter_gate->check(norm, &transcript_rules, gctx);
                if (kept.empty()) {
                    return finish(false, "followup_chatter_drop", false);
                }
            }
            return finish(true, "followup_sidechat", owner_ok);
        } catch (...) {
            return finish(false, "followup_stt_error", false);
        }
    }

    // 100% Speaker-Agnostic VAD-Gated Acoustic Wake Spotter (Stage-1B):
    // Catches heavily accented, noisy (-3/-6 dB fan), or arbitrary custom wake phrases even when
    // openWakeWord's 200 KB classifier scores 0.00-0.03! Never cheats with owner voice; enforces
    // *_self hard-block and strict phonetic + high-confidence Moonshine agreement.
    WakeVerifyResult verify_vad_spotter(
        const std::string &      model_name,
        std::span<const int16_t> pcm16,
        std::span<const float>   clean_16k,
        bool                     playback_on) {
        const auto t0 = std::chrono::steady_clock::now();
        WakeVerifyResult out;
        out.accepted = false;
        out.speaker  = "unknown";
        auto finish = [&](bool accepted, std::string reason, bool verified_owner) {
            out.accepted       = accepted;
            out.reason         = std::move(reason);
            out.verified_owner = verified_owner;
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return out;
        };

        if (playback_on && !aec_enabled) {
            return finish(false, "vad_spotter_playback", false);
        }
        if (!has_stt()) {
            return finish(false, "vad_spotter_no_stt", false);
        }

        std::vector<float> audio_f32;
        if (clean_16k.size() >= 4800) {
            audio_f32.assign(clean_16k.begin(), clean_16k.end());
        } else {
            audio_f32.resize(pcm16.size());
            for (size_t i = 0; i < pcm16.size(); ++i) audio_f32[i] = static_cast<float>(pcm16[i]) / 32768.0f;
            if (dpdfnet.is_loaded() && audio_f32.size() >= 4800) {
                audio_f32 = dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
            } else if (wake_dpdfnet.is_loaded() && audio_f32.size() >= 4800) {
                audio_f32 = wake_dpdfnet.denoise(audio_f32, 16000, /*attn_limit_db=*/15.0f);
            }
        }
        if (audio_f32.size() < 4800) {
            return finish(false, "vad_spotter_short", false);
        }

        // Enforce *_self echo hard-block BEFORE accepting (zero self-wake!)
        bool owner_ok = false;
        if (has_enrolled_speakers() || speaker_id.is_loaded() || !speaker_id_path.empty()) {
            bool spk_blocked = false;
            llama_voice::SpeakerMatch sm;
            if (identify_utterance_speaker_locked(audio_f32, 16000, sm, &spk_blocked, &out.speaker_emb)) {
                owner_ok        = true;
                out.speaker     = sm.name;
                out.speaker_cos = sm.score;
            } else if (spk_blocked) {
                out.self_cos = sm.score;
                return finish(false, "vad_spotter_self:" + sm.name, false);
            }
        }

        try {
            float best_vs_joint = -200.0f;
            auto record_vs_llr = [&](const WakeLlrScore & ws, const std::string & ph) {
                const float j = wake_llr_joint_score(ws);
                if (j > best_vs_joint) {
                    best_vs_joint      = j;
                    out.llr_avg        = ws.ps.avg_logprob;
                    out.llr_min        = ws.ps.min_tok_logprob;
                    out.llr_margin     = ws.ps.avg_margin;
                    out.llr_min_margin = ws.ps.min_tok_margin;
                    out.llr_key_avg    = ws.key_avg_logprob;
                    out.llr_key_min    = ws.key_min_logprob;
                    out.llr_key_margin = ws.key_avg_margin;
                    out.llr_phrase     = ph;
                }
                out.llr_ms += ws.ps.ms;
            };
            auto count_words = [](const std::string & s) -> int {
                int n = 0;
                bool in_w = false;
                for (unsigned char c : s) {
                    if (std::isalnum(c)) {
                        if (!in_w) { ++n; in_w = true; }
                    } else {
                        in_w = false;
                    }
                }
                return n;
            };
            auto llr_pass_vad = [&](const WakeLlrScore & ws, const std::string & stt_txt) -> bool {
                if (!wake_llr || !stt_has_llr()) return false;
                if (count_words(stt_txt) >= 5) return false; // never override fluent multi-word dialogue/TV
                if (stt_is_cohere) {
                    if (ws.ps.avg_logprob >= -2.95f && ws.ps.min_tok_logprob >= -7.00f && ws.ps.avg_margin >= -2.15f &&
                        ws.key_avg_logprob >= -3.35f && ws.key_avg_margin >= -2.60f) return true;
                    // Broadband noise (e.g. kitchen range hood) masks unvoiced greeting /h/ ("Hey") while the
                    // distinctive voiced wake keyword itself punches through the 24-layer Conformer cleanly:
                    // accept when EVERY subword token of the keyword is strongly supported acoustically.
                    if (ws.ps.avg_logprob >= -3.45f &&
                        ws.key_avg_logprob >= -2.45f && ws.key_min_logprob >= -4.80f && ws.key_avg_margin >= -2.05f) {
                        return true;
                    }
                    return false;
                }
                return ws.ps.avg_logprob >= -3.15f && ws.ps.min_tok_logprob >= -7.50f && ws.ps.avg_margin >= -2.50f &&
                       ws.key_avg_logprob >= -3.70f && ws.key_avg_margin >= -3.00f;
            };
            // Opening-window rescue for one-breath commands >= 5 words ("Drop is turn off the heat." /
            // "Garbage, set the kitchen to 100%."): instead of hard-blocking LLR on >= 5 words, isolate
            // ONLY the opening ~0.85-1.00 s from active speech onset (first 1-2 words, never mid-sentence
            // TV/meeting homophones like word #6 "jealous") and require strict opening wake STT or LLR!
            auto try_opening_prefix_rescue = [&](std::span<const float> clip, const std::string & full_stt, const char * tag, std::string & hit_reason) -> bool {
                if (count_words(full_stt) < 4 || clip.size() < 16000) return false;
                constexpr size_t kWin = 512;
                size_t onset_sample = 0;
                bool found_onset = false;
                if (has_vad()) {
                    auto vst = vad.make_state();
                    for (size_t off = 0; off + kWin <= clip.size(); off += kWin) {
                        float tmp[kWin];
                        double s2 = 0.0;
                        for (size_t k = 0; k < kWin; ++k) {
                            tmp[k] = clip[off + k];
                            s2 += static_cast<double>(tmp[k]) * static_cast<double>(tmp[k]);
                        }
                        const float rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(kWin)));
                        if (rms > 1.5e-3f && rms < 0.050f) {
                            const float g = std::min(5.0f, 0.080f / rms);
                            for (size_t k = 0; k < kWin; ++k) tmp[k] = std::clamp(tmp[k] * g, -1.0f, 1.0f);
                        }
                        if (vad.process_chunk(std::span<const float>(tmp, kWin), vst) >= 0.30f) {
                            onset_sample = off;
                            found_onset = true;
                            break;
                        }
                    }
                }
                if (!found_onset) {
                    float peak_rms = 0.0f;
                    for (size_t off = 0; off + kWin <= clip.size(); off += kWin) {
                        double s2 = 0.0;
                        for (size_t k = 0; k < kWin; ++k) s2 += static_cast<double>(clip[off + k]) * static_cast<double>(clip[off + k]);
                        peak_rms = std::max(peak_rms, static_cast<float>(std::sqrt(s2 / static_cast<double>(kWin))));
                    }
                    const float thr = std::max(0.012f, 0.25f * peak_rms);
                    for (size_t off = 0; off + kWin <= clip.size(); off += kWin) {
                        double s2 = 0.0;
                        for (size_t k = 0; k < kWin; ++k) s2 += static_cast<double>(clip[off + k]) * static_cast<double>(clip[off + k]);
                        if (static_cast<float>(std::sqrt(s2 / static_cast<double>(kWin))) >= thr) {
                            onset_sample = off;
                            break;
                        }
                    }
                }
                const size_t p0 = (onset_sample > 2400) ? (onset_sample - 2400) : 0;
                const size_t lens[2] = { 16000, 12800 }; // 1.00 s opening prefix, then tighter 0.80 s if >=4 words
                for (size_t li = 0; li < 2; ++li) {
                    const size_t p1 = std::min(clip.size(), p0 + lens[li]);
                    if (p1 < p0 + 4800) continue;
                    std::span<const float> pref = clip.subspan(p0, p1 - p0);
                    WakeLlrScore llr_p;
                    std::string llr_p_ph;
                    // allow_short_suffix=true on ONLY the tight opening 0.80-1.00 s prefix so bare
                    // "Jarvis, <cmd>" one-breath utterances ("Drop is turn off the heat.") match cleanly!
                    auto mp = transcribe_and_score_wake_locked(
                        pref, 16000, /*max_tokens=*/8, model_name,
                        wake_llr && stt_has_llr(), &llr_p, &llr_p_ph, /*allow_short_suffix=*/true);
                    if (wake_llr && stt_has_llr() && llr_p.ps.avg_logprob > -99.0f) {
                        record_vs_llr(llr_p, llr_p_ph);
                    }
                    if (matches_wake_phrase_strict_or_custom(model_name, mp.text, wake_custom_phrases) &&
                        (stt_is_whisper || mp.avg_logprob >= wake_vad_min_logprob)) {
                        out.stt_text    = mp.text;
                        out.stt_logprob = mp.avg_logprob;
                        hit_reason      = std::string("vad_stt_") + tag;
                        return true;
                    }
                    const int pw = count_words(mp.text);
                    if (pw <= 3 && wake_llr && stt_has_llr() && stt_is_cohere &&
                        llr_p.ps.avg_logprob >= -2.95f && llr_p.ps.min_tok_logprob >= -7.00f &&
                        llr_p.ps.avg_margin >= -2.15f &&
                        llr_p.key_avg_logprob >= -2.95f && llr_p.key_min_logprob >= -5.60f &&
                        llr_p.key_avg_margin >= -2.30f) {
                        out.stt_text    = mp.text;
                        out.stt_logprob = mp.avg_logprob;
                        hit_reason      = std::string("vad_llr_") + tag;
                        return true;
                    }
                    if (pw <= 3) break; // No need for tighter 0.80 s retry if already <= 3 words
                }
                return false;
            };

            WakeLlrScore llr_sc;
            std::string llr_ph;
            auto mres = transcribe_and_score_wake_locked(
                audio_f32, 16000, /*max_tokens=*/14, model_name,
                wake_llr && stt_has_llr(), &llr_sc, &llr_ph, /*allow_short_suffix=*/false);
            out.stt_text      = mres.text;
            out.full_stt_text = mres.text;
            out.stt_logprob   = mres.avg_logprob;
            if (wake_llr && stt_has_llr() && llr_sc.ps.avg_logprob > -99.0f) {
                record_vs_llr(llr_sc, llr_ph);
            }
            if (matches_wake_phrase_strict_or_custom(model_name, mres.text, wake_custom_phrases)) {
                const bool conf_ok = stt_is_whisper || (mres.avg_logprob >= wake_vad_min_logprob);
                if (conf_ok) {
                    return finish(true, "vad_stt_spotter", owner_ok);
                }
                // Fall through to LLR / active crop / Stage-2 noisy recovery rather than discarding a low-conf hit!
            }
            if (llr_pass_vad(llr_sc, mres.text)) {
                return finish(true, "vad_llr_spotter", owner_ok);
            }
            {
                std::string pref_r;
                if (try_opening_prefix_rescue(audio_f32, mres.text, "prefix", pref_r)) {
                    return finish(true, std::move(pref_r), owner_ok);
                }
            }
            // Focused active-speech crop if burst exceeded 1.5 s (e.g. noisy lead-in before wake word)
            if (audio_f32.size() > 24000) {
                auto crop = extract_active_speech_crop(audio_f32, 24000);
                if (crop.size() >= 4800) {
                    WakeLlrScore llr_cr;
                    std::string llr_cr_ph;
                    auto mcr = transcribe_and_score_wake_locked(
                        crop, 16000, /*max_tokens=*/14, model_name,
                        wake_llr && stt_has_llr(), &llr_cr, &llr_cr_ph, /*allow_short_suffix=*/false);
                    if (wake_llr && stt_has_llr() && llr_cr.ps.avg_logprob > -99.0f) {
                        record_vs_llr(llr_cr, llr_cr_ph);
                    }
                    if (matches_wake_phrase_strict_or_custom(model_name, mcr.text, wake_custom_phrases) &&
                        (stt_is_whisper || mcr.avg_logprob >= wake_vad_min_logprob)) {
                        out.stt_text    = mcr.text;
                        out.stt_logprob = mcr.avg_logprob;
                        return finish(true, "vad_stt_crop", owner_ok);
                    }
                    if (llr_pass_vad(llr_cr, mcr.text)) {
                        out.stt_text    = mcr.text;
                        out.stt_logprob = mcr.avg_logprob;
                        return finish(true, "vad_llr_crop", owner_ok);
                    }
                }
            }
            // Raw fallback: clean rooms (100% wet DPDFNet softened consonants) OR noise-trained Cohere Conformer
            if (clean_16k.size() >= 4800 && pcm16.size() >= 4800) {
                std::vector<float> raw_f32(pcm16.size());
                for (size_t i = 0; i < pcm16.size(); ++i) raw_f32[i] = static_cast<float>(pcm16[i]) / 32768.0f;
                const float vs_raw_snr = estimate_clip_snr_db(raw_f32);
                if (vs_raw_snr >= 10.0f || stt_is_cohere) {
                    auto raw_win = (raw_f32.size() > 32000) ? extract_active_speech_crop(raw_f32, 28000) : raw_f32;
                    if (raw_win.size() >= 4800) {
                        WakeLlrScore llr_raw;
                        std::string llr_raw_ph;
                        auto mraw = transcribe_and_score_wake_locked(
                            raw_win, 16000, /*max_tokens=*/14, model_name,
                            wake_llr && stt_has_llr(), &llr_raw, &llr_raw_ph, /*allow_short_suffix=*/false);
                        if (count_words(mraw.text) > count_words(out.full_stt_text)) {
                            out.full_stt_text = mraw.text;
                        }
                        if (wake_llr && stt_has_llr() && llr_raw.ps.avg_logprob > -99.0f) {
                            record_vs_llr(llr_raw, llr_raw_ph);
                        }
                        if (matches_wake_phrase_strict_or_custom(model_name, mraw.text, wake_custom_phrases) &&
                            (stt_is_whisper || mraw.avg_logprob >= wake_vad_min_logprob)) {
                            out.stt_text    = mraw.text;
                            out.stt_logprob = mraw.avg_logprob;
                            return finish(true, "vad_stt_raw", owner_ok);
                        }
                        if (llr_pass_vad(llr_raw, mraw.text)) {
                            out.stt_text    = mraw.text;
                            out.stt_logprob = mraw.avg_logprob;
                            return finish(true, "vad_llr_raw", owner_ok);
                        }
                        {
                            std::string pref_r;
                            if (try_opening_prefix_rescue(raw_win, mraw.text, "raw_prefix", pref_r)) {
                                return finish(true, std::move(pref_r), owner_ok);
                            }
                        }
                        if (mraw.text.empty() || compute_clip_rms(raw_win) < 0.035f) {
                            auto raw_agc = (raw_win.size() > 24000)
                                ? extract_active_speech_crop(raw_win, 24000)
                                : raw_win;
                            apply_stage2_agc(raw_agc);
                            if (raw_agc.size() >= 4800) {
                                WakeLlrScore llr_ra;
                                std::string llr_ra_ph;
                                auto mra = transcribe_and_score_wake_locked(
                                    raw_agc, 16000, /*max_tokens=*/14, model_name,
                                    wake_llr && stt_has_llr(), &llr_ra, &llr_ra_ph, /*allow_short_suffix=*/false);
                                if (wake_llr && stt_has_llr() && llr_ra.ps.avg_logprob > -99.0f) {
                                    record_vs_llr(llr_ra, llr_ra_ph);
                                }
                                if (matches_wake_phrase_strict_or_custom(model_name, mra.text, wake_custom_phrases) &&
                                    (stt_is_whisper || mra.avg_logprob >= wake_vad_min_logprob)) {
                                    out.stt_text    = mra.text;
                                    out.stt_logprob = mra.avg_logprob;
                                    return finish(true, "vad_stt_raw_agc", owner_ok);
                                }
                                if (llr_pass_vad(llr_ra, mra.text)) {
                                    out.stt_text    = mra.text;
                                    out.stt_logprob = mra.avg_logprob;
                                    return finish(true, "vad_llr_raw_agc", owner_ok);
                                }
                            }
                        }
                    }
                }
                if (vs_raw_snr < 10.0f) {
                    // Noisy-room Stage-2 over-suppression recovery (< 10 dB SNR, 0% idle CPU, 0 VRAM):
                    // DPDFNet8(attn_limit_db=15 dB / 12 dB) STFT gain floor + AGC + tight 1.1 s crop.
                    static const bool allow_floor_recover = []() {
                        const char * ev = std::getenv("GGML_ARIFI_WAKE_FLOOR_RECOVER");
                        return !(ev && ev[0] == '0');
                    }();
                    const llama_voice::DpdfNetModel * dp_m = dpdfnet.is_loaded()
                        ? &dpdfnet
                        : (wake_dpdfnet.is_loaded() ? &wake_dpdfnet : nullptr);
                    if (allow_floor_recover && dp_m && dp_m->config().sample_rate == 16000) {
                        const bool vs_block_oww = wake_verify_strong && !owner_ok && has_stt() && !stt_is_whisper;
                        auto eval_vs_floor = [&](const std::vector<float> & c_audio, const char * fl_tag, bool run_oww, std::string & hit_reason) -> bool {
                            if (c_audio.size() < 4800) return false;
                            if (run_oww && !vs_block_oww && wake.is_loaded()) {
                                std::vector<int16_t> pcm(c_audio.size() + 8000, 0);
                                for (size_t i = 0; i < c_audio.size(); ++i) {
                                    pcm[i] = static_cast<int16_t>(std::lround(std::clamp(c_audio[i], -1.0f, 1.0f) * 32767.0f));
                                }
                                const float pk = wake.scan_clip_peak(model_name, pcm, /*with_room_noise_filter=*/false);
                                if (pk >= std::max(wake_strong_thresh, 0.72f)) {
                                    hit_reason = std::string("vad_") + fl_tag + "_oww";
                                    return true;
                                }
                            }
                            auto test_win = [&](std::span<const float> w, const char * sfx) -> bool {
                                if (w.size() < 4800) return false;
                                WakeLlrScore llr_r;
                                std::string llr_r_ph;
                                auto mr = transcribe_and_score_wake_locked(
                                    w, 16000, /*max_tokens=*/14, model_name,
                                    wake_llr && stt_has_llr(), &llr_r, &llr_r_ph, /*allow_short_suffix=*/false);
                                if (wake_llr && stt_has_llr() && llr_r.ps.avg_logprob > -99.0f) {
                                    record_vs_llr(llr_r, llr_r_ph);
                                }
                                if (matches_wake_phrase_strict_or_custom(model_name, mr.text, wake_custom_phrases) &&
                                    (stt_is_whisper || mr.avg_logprob >= wake_vad_min_logprob)) {
                                    out.stt_text    = mr.text;
                                    out.stt_logprob = mr.avg_logprob;
                                    hit_reason      = std::string("vad_") + fl_tag + sfx + "_stt";
                                    return true;
                                }
                                if (llr_pass_vad(llr_r, mr.text)) {
                                    out.stt_text    = mr.text;
                                    out.stt_logprob = mr.avg_logprob;
                                    hit_reason      = std::string("vad_") + fl_tag + sfx + "_llr";
                                    return true;
                                }
                                return false;
                            };
                            auto win = (c_audio.size() > 28000) ? extract_active_speech_crop(c_audio, 28000) : c_audio;
                            if (test_win(win.size() >= 4800 ? std::span<const float>(win) : std::span<const float>(c_audio), "")) {
                                return true;
                            }
                            if (c_audio.size() > 19200) {
                                size_t rms_start = 0;
                                auto crop11 = extract_active_speech_crop(c_audio, 17600, &rms_start);
                                if (test_win(crop11, "_c11")) return true;
                                size_t vad_start = 0;
                                auto crop11_v = extract_vad_speech_crop(c_audio, 17600, &vad, &vad_start);
                                const size_t diff = (vad_start > rms_start) ? (vad_start - rms_start) : (rms_start - vad_start);
                                if (!crop11_v.empty() && diff >= 1600) {
                                    if (test_win(crop11_v, "_v11")) return true;
                                }
                            }
                            return false;
                        };
                        std::string hit_r;
                        auto clean_f = dp_m->denoise(raw_f32, 16000, /*attn_limit_db=*/15.0f);
                        if (clean_f.size() >= 4800) {
                            apply_stage2_agc(clean_f);
                            if (eval_vs_floor(clean_f, "floor15", true, hit_r)) {
                                return finish(true, std::move(hit_r), owner_ok);
                            }
                        }
                        if (vs_raw_snr < 4.0f) {
                            auto clean12 = dp_m->denoise(raw_f32, 16000, /*attn_limit_db=*/12.0f);
                            if (clean12.size() >= 4800) {
                                apply_stage2_agc(clean12);
                                if (eval_vs_floor(clean12, "floor12", false, hit_r)) {
                                    return finish(true, std::move(hit_r), owner_ok);
                                }
                            }
                        }
                    }
                }
            }
            return finish(false, "vad_spotter_mismatch", false);
        } catch (...) {
            return finish(false, "vad_spotter_error", false);
        }
    }

    void load_recent_wake_events_from(const std::string & jsonl_path) {
        if (jsonl_path.empty()) return;
        std::ifstream ifs(jsonl_path);
        if (!ifs) return;
        std::deque<std::string> tail;
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.size() < 2 || line.front() != '{' || line.back() != '}') continue;
            tail.push_back(std::move(line));
            if (tail.size() > 50) tail.pop_front();
        }
        std::lock_guard<std::mutex> lk(wake_log_mu);
        recent_wake_events = std::move(tail);
    }

    std::string build_wake_events_json(size_t limit = 25) const {
        if (limit == 0) limit = 1;
        if (limit > 50) limit = 50;
        std::lock_guard<std::mutex> lk(wake_log_mu);
        const size_t n = std::min(limit, recent_wake_events.size());
        std::ostringstream out;
        out << "{\"count\":" << n << ",\"total_buffered\":" << recent_wake_events.size()
            << ",\"nearmiss_checked\":" << wake_nearmiss_checked.load()
            << ",\"nearmiss_rescued\":" << wake_nearmiss_rescued.load()
            << ",\"vad_spotter_checked\":" << wake_vad_checked.load()
            << ",\"vad_spotter_rescued\":" << wake_vad_rescued.load()
            << ",\"events\":[";
        // Return newest first for convenient live diagnostics display
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) out << ",";
            out << recent_wake_events[recent_wake_events.size() - 1 - i];
        }
        out << "]}";
        return out.str();
    }

    void log_wake_detection(
        const llama_voice::WakeWordDetection & det,
        std::span<const int16_t>               recent_pcm16 = {},
        const WakeVerifyResult *               ver          = nullptr) {
        const std::time_t now_t = std::time(nullptr);
        std::tm lt{};
        llama_voice::platform::local_time(now_t, lt);
        char tbuf[64] = {};
        std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%S", &lt);
        char fts[32] = {};
        std::strftime(fts, sizeof(fts), "%Y%m%d-%H%M%S", &lt);

        const bool accepted = (ver == nullptr) ? true : ver->accepted;
        std::string clip_name;
        if (!wake_log_dir.empty() && (accepted || !det.is_nearmiss)) {
            std::error_code ec;
            std::filesystem::create_directories(wake_log_dir, ec);
            if (!recent_pcm16.empty()) {
                char cbuf[128];
                std::snprintf(cbuf, sizeof(cbuf), "%s_%s_%.2f_%s.wav",
                              fts, det.model.c_str(), det.probability, accepted ? "hit" : "rej");
                clip_name = cbuf;
                (void) llama_voice::io::write_wav_pcm16(
                    (std::filesystem::path(wake_log_dir) / clip_name).string(), recent_pcm16, 16000);
            }
        }

        std::ostringstream ls;
        ls << "{\"time\":\"" << tbuf
           << "\",\"model\":\"" << json_escape(det.model)
           << "\",\"peak\":" << det.probability
           << ",\"detected\":" << (accepted ? "true" : "false")
           << ",\"filtered\":" << (det.from_filtered ? "true" : "false")
           << ",\"nearmiss\":" << (det.is_nearmiss ? "true" : "false");
        if (ver != nullptr) {
            ls << ",\"reason\":\"" << json_escape(ver->reason)
               << "\",\"speaker\":\"" << json_escape(ver->speaker)
               << "\",\"owner_cos\":" << ver->speaker_cos
               << ",\"self_cos\":" << ver->self_cos;
            if (!ver->stt_text.empty()) {
                ls << ",\"wake_stt\":\"" << json_escape(ver->stt_text) << "\"";
            }
            if (ver->llr_avg > -90.0f) {
                ls << ",\"llr_avg\":" << ver->llr_avg;
            }
        }
        if (!clip_name.empty()) {
            ls << ",\"clip\":\"" << json_escape(clip_name) << "\"";
        }
        ls << "}";
        const std::string ev_json = ls.str();
        std::lock_guard<std::mutex> lk(wake_log_mu);
        recent_wake_events.push_back(ev_json);
        if (recent_wake_events.size() > 50) recent_wake_events.pop_front();
        if (!wake_log_dir.empty()) {
            std::ofstream ofs(std::filesystem::path(wake_log_dir) / "events.jsonl", std::ios::app);
            if (ofs) ofs << ev_json << "\n";
        }
    }

    bool has_reverb_voice(const std::string & voice_name) const {
        if (voice_name.empty() || voice_count_.load(std::memory_order_acquire) == 0) return false;
        std::lock_guard<std::mutex> mlk(meta_mu);
        return voices_meta.find(voice_name) != voices_meta.end();
    }

    bool has_qwen3_speaker_cached(const std::string & voice_name) const {
        if (voice_name.empty()) return false;
        std::string v = voice_name;
        for (char & c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v.rfind("qwen:", 0) == 0)  v = v.substr(5);
        else if (v.rfind("qwen3:", 0) == 0) v = v.substr(6);
        for (const auto & spk : qwen3_tts_speakers_cache) {
            if (spk == v) return true;
        }
        return false;
    }

    static std::string current_local_iso_time() {
        const std::time_t now_t = std::time(nullptr);
        std::tm lt{};
        llama_voice::platform::local_time(now_t, lt);
        char tbuf[64] = {};
        std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%S", &lt);
        return std::string(tbuf);
    }

    bool resolve_breeze_persona_ref_locked(
        const std::string & voice_name,
        std::string &       out_ref_wav,
        std::string &       out_ref_text) const {
        const std::string eff = voice_name.empty() ? default_voice : voice_name;
        const std::string stripped = llama_voice::BreezeActorRouter::strip_preset_suffix(eff);
        std::vector<std::string> dirs;
        std::string fallback_txt;
        auto check_voice = [&](const std::string & key) {
            if (key.empty()) return;
            auto it = voices.find(key);
            if (it != voices.end()) {
                if (!it->second.source_dir.empty()) dirs.push_back(it->second.source_dir);
                if (fallback_txt.empty() && !it->second.profile.transcript.empty()) {
                    fallback_txt = it->second.profile.transcript;
                }
            }
        };
        check_voice(eff);
        check_voice(stripped);
        const std::string root = llama_voice::VoiceDirectives::split_voice_name(stripped).root_base;
        if (root != stripped) check_voice(root);
        if (!voices_dir.empty()) dirs.push_back(voices_dir);
        return llama_voice::BreezeActorRouter::resolve_persona_ref(eff, dirs, fallback_txt, out_ref_wav, out_ref_text);
    }

    bool has_breeze_persona_ref(const std::string & voice_name) const {
        std::vector<std::string> dirs;
        std::string fallback_txt;
        std::string eff;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            eff = voice_name.empty() ? default_voice_meta : voice_name;
            const std::string stripped = llama_voice::BreezeActorRouter::strip_preset_suffix(eff);
            auto check_voice = [&](const std::string & key) {
                if (key.empty()) return;
                auto it = voices_meta.find(key);
                if (it != voices_meta.end()) {
                    if (!it->second.source_dir.empty()) dirs.push_back(it->second.source_dir);
                    if (fallback_txt.empty() && !it->second.transcript.empty()) {
                        fallback_txt = it->second.transcript;
                    }
                }
            };
            check_voice(eff);
            check_voice(stripped);
            const std::string root = llama_voice::VoiceDirectives::split_voice_name(stripped).root_base;
            if (root != stripped) check_voice(root);
        }
        if (!voices_dir.empty()) dirs.push_back(voices_dir);
        std::string w, t;
        return llama_voice::BreezeActorRouter::resolve_persona_ref(eff, dirs, fallback_txt, w, t);
    }

    bool use_breeze_tts_for(
        const std::string & voice_name,
        const std::string & model_name        = "",
        const std::string & text              = "",
        const std::string & explicit_instruct = "",
        const std::string & explicit_lang     = "") const {
        if (!has_breeze_tts()) return false;
        if (!has_reverb() && !has_kokoro() && !has_kale() && !has_qwen3_tts()) return true;
        const std::string eff_voice = voice_name.empty() ? get_default_voice() : voice_name;
        const bool need_ref_probe = breeze_voices_all || !breeze_voices_list.empty() || breeze_actor_auto;
        const bool has_ref = need_ref_probe ? has_breeze_persona_ref(eff_voice) : false;
        return llama_voice::BreezeActorRouter::should_auto_route_breeze(
            text, voice_name, model_name, explicit_instruct, explicit_lang,
            breeze_voices_all, breeze_voices_list, breeze_actor_auto, has_ref);
    }

    bool use_qwen3_tts_for(
        const std::string & voice_name,
        const std::string & model_name        = "",
        const std::string & text              = "",
        const std::string & explicit_instruct = "",
        const std::string & explicit_lang     = "") const {
        if (!has_qwen3_tts()) return false;
        if (use_breeze_tts_for(voice_name, model_name, text, explicit_instruct, explicit_lang)) return false;
        if (!has_reverb() && !has_kokoro() && !has_kale()) return true;
        if (!voice_name.empty()) {
            std::string vl = voice_name;
            for (char & c : vl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (vl.rfind("qwen:", 0) == 0 || vl.rfind("qwen3:", 0) == 0) return true;
            if (!has_reverb_voice(voice_name) && has_qwen3_speaker_cached(vl)) return true;
        }
        if (!model_name.empty()) {
            std::string ml = model_name;
            for (char & c : ml) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ml.find("qwen") != std::string::npos) return true;
        }
        if (qwen3_actor_auto && !llama_voice::BreezeActorRouter::is_fast_preset(voice_name)) {
            const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", explicit_lang, explicit_instruct);
            const bool has_inst = !llama_voice::BreezeActorRouter::trim(explicit_instruct).empty() ||
                                  !llama_voice::BreezeActorRouter::trim(parsed.final_instruct).empty();
            if (has_inst && (voice_name.empty() || !has_reverb_voice(voice_name))) {
                return true;
            }
        }
        return false;
    }

    bool use_kokoro_for(const std::string & voice_name, const std::string & model_name = "") const {
        if (!has_kokoro()) return false;
        if (use_qwen3_tts_for(voice_name, model_name)) return false;
        if (!has_reverb() && !has_kale()) return true;
        // Exact Kokoro voice ID always wins over a generic/stale model hint (e.g. model="reverb-tts" from HA Wyoming)
        if (!voice_name.empty() && !has_reverb_voice(voice_name) && has_kokoro_voice_cached(voice_name)) {
            return true;
        }
        if (!model_name.empty()) {
            std::string ml = model_name;
            for (char & c : ml) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ml.find("kokoro") != std::string::npos) return true;
            if (ml.find("kale") != std::string::npos || ml.find("reverb") != std::string::npos) return false;
        }
        return false;
    }

    bool use_kale_for(const std::string & voice_name, const std::string & model_name = "") const {
        if (!has_kale()) return false;
        if (use_kokoro_for(voice_name, model_name)) return false;
        if (!has_reverb() && !has_kokoro()) return true;
        if (!voice_name.empty() && !has_reverb_voice(voice_name) && kale.has_voice(voice_name)) {
            return true;
        }
        if (!model_name.empty()) {
            std::string ml = model_name;
            for (char & c : ml) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ml.find("kale") != std::string::npos) return true;
            if (ml.find("reverb") != std::string::npos || ml.find("kokoro") != std::string::npos) return false;
        }
        return !has_reverb();
    }

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    // Track real-time TTS speaker end horizon (used by both live AEC and Smart Follow-Up Mode)
    void record_tts_playback_duration(size_t n_samples, uint32_t rate) {
        if (n_samples == 0 || rate == 0) return;
        const int64_t now = now_ms();
        const int64_t dur_ms = static_cast<int64_t>((static_cast<uint64_t>(n_samples) * 1000ULL + rate / 2) / rate);
        std::lock_guard<std::mutex> lk(last_wake_mu);
        const int64_t base = (last_tts_end_ms > now) ? last_tts_end_ms : now;
        last_tts_end_ms = std::min(base + dur_ms, now + 30000);
    }

    // Tap outgoing TTS audio (Wyoming, HTTP /v1/audio/speech, or /v1/realtime) into live AEC reference ring.
    void tap_playback_ref_f32(std::span<const float> audio, uint32_t rate) {
        if (audio.empty() || rate == 0) return;
        record_tts_playback_duration(audio.size(), rate);
        if (!aec_enabled) return;
        playback_ref_ring.push_audio(audio, rate, now_ms());
    }

    void tap_playback_ref_pcm16(std::span<const int16_t> pcm, uint32_t rate) {
        if (pcm.empty() || rate == 0) return;
        record_tts_playback_duration(pcm.size(), rate);
        if (!aec_enabled) return;
        std::vector<float> ref_f(pcm.size());
        constexpr float inv = 1.0f / 32768.0f;
        for (size_t i = 0; i < pcm.size(); ++i) ref_f[i] = static_cast<float>(pcm[i]) * inv;
        playback_ref_ring.push_audio(ref_f, rate, now_ms());
    }

    static bool is_omnivoice_zero_ref_voice(const std::string & name) {
        const std::string low = llama_voice::VoiceDirectives::to_lower_ascii(llama_voice::VoiceDirectives::trim(name));
        return low == "auto" || low == "design" || low == "none" || low == "omnivoice";
    }

    // Thread-safe Reverb voice resolution (protects against live /v1/audio/voices/clone & DELETE races).
    bool resolve_voice_locked(const std::string & requested, VoiceEntry & out) const {
        if (has_omnivoice() && is_omnivoice_zero_ref_voice(requested)) {
            out = VoiceEntry{};
            out.profile.name     = requested;
            out.profile.language = "en";
            out.profile.n_frames = 0;
            return true;
        }
        if (voices.empty()) return false;
        if (!requested.empty()) {
            auto it = voices.find(requested);
            if (it != voices.end()) {
                out = it->second;
                return true;
            }
        }
        auto it = voices.find(default_voice);
        if (it != voices.end()) {
            out = it->second;
            return true;
        }
        out = voices.begin()->second;
        return true;
    }

    bool try_resolve_voice(const std::string & requested, VoiceEntry & out) const {
        std::lock_guard<std::mutex> lk(synth_mu);
        return resolve_voice_locked(requested, out);
    }

    std::string get_default_voice() const {
        std::lock_guard<std::mutex> mlk(meta_mu);
        return default_voice_meta;
    }

    // Fine-grained per-engine lazy GPU wake: reloads ONLY the specific GPU engine requested
    // instead of waking all 6+ GPU models at once (cuts idle wake latency 3x & keeps RAM lean!).
    bool ensure_dac_loaded_locked(std::string * err = nullptr) {
        if (dac_path.empty() || pipeline.is_dac_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        auto ropts = load_opts;
        ropts.use_vulkan     = use_gpu_for_tts();
        ropts.shared_backend = ropts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        ropts.shared_allocr  = ropts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!pipeline.load_dac_only(dac_path, ropts, err)) return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Loaded shared HiggsDAC (%s, 43 MiB) in %.0f ms\n",
                     ropts.use_vulkan ? "GPU" : "CPU", ms);
        return true;
    }

    bool ensure_reverb_loaded_locked(std::string * err = nullptr) {
        if (!has_reverb()) return true;
        if (!ensure_dac_loaded_locked(err)) return false;
        if (pipeline.is_model_loaded()) {
            reverb_last_used_ms.store(now_ms());
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto ropts = load_opts;
        ropts.use_vulkan     = use_gpu_for_tts();
        ropts.shared_backend = ropts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        ropts.shared_allocr  = ropts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!pipeline.load_model_only(reverb_path, ropts, err)) return false;
        reverb_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Reverb-TTS (%s) in %.0f ms\n",
                     ropts.use_vulkan ? "GPU" : "CPU", ms);
        return true;
    }

    bool ensure_breeze_tts_loaded_locked(std::string * err = nullptr) {
        if (!has_breeze_tts()) return false;
        if (breeze_tts.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::BreezeTtsLoadOptions bopts;
        bopts.use_vulkan     = use_gpu_for_breeze_tts();
        bopts.gpu_device     = load_opts.gpu_device;
        bopts.cpu_threads    = load_opts.cpu_threads;
        bopts.shared_backend = bopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        bopts.shared_allocr  = bopts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!breeze_tts.load(breeze_tts_path, breeze_dec_path, breeze_enc_path, bopts, err)) return false;
        breeze_tts_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Breeze-TTS-2 (%s, quant=%s, enc=%s) in %.0f ms\n",
                     breeze_tts.backend_name().c_str(), breeze_tts.config().quant.c_str(),
                     breeze_tts.has_encoder() ? "yes" : "no", ms);
        return true;
    }

    bool ensure_ap_bwe_loaded_locked(std::string * err = nullptr) {
        if (!has_ap_bwe()) return false;
        if (ap_bwe.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::ApBweLoadOptions bopts;
        bopts.use_vulkan     = use_gpu_for_ap_bwe();
        bopts.gpu_device     = load_opts.gpu_device;
        bopts.cpu_threads    = load_opts.cpu_threads;
        bopts.shared_backend = bopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        if (!ap_bwe.load(ap_bwe_path, bopts, err)) return false;
        if (bopts.use_vulkan) ap_bwe.set_shared_allocr(shared_gpu_allocr());
        ap_bwe_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Engine #23 AP-BWE (%uk->%uk, %s, %.1f MiB) in %.0f ms\n",
                     ap_bwe.config().lr_sample_rate / 1000u, ap_bwe.config().sample_rate / 1000u,
                     ap_bwe.backend_name().c_str(), ap_bwe.weight_bytes() / (1024.0 * 1024.0), ms);
        return true;
    }

    bool ensure_overtone_loaded_locked(std::string * err = nullptr) {
        if (!has_overtone()) return false;
        if (overtone.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::OvertoneLoadOptions oopts;
        oopts.use_vulkan     = use_gpu_for_overtone();
        oopts.gpu_device     = load_opts.gpu_device;
        oopts.cpu_threads    = load_opts.cpu_threads;
        oopts.shared_backend = oopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        if (!overtone.load(overtone_path, oopts, err)) return false;
        if (oopts.use_vulkan) overtone.set_shared_allocr(shared_gpu_allocr());
        overtone_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Engine #22 Overtone (%s, %s, %.1f MiB) in %.0f ms\n",
                     overtone.config().variant.c_str(), overtone.backend_name().c_str(),
                     overtone.weight_bytes() / (1024.0 * 1024.0), ms);
        return true;
    }

    bool ensure_qwen3_tts_loaded_locked(std::string * err = nullptr) {
        if (!has_qwen3_tts()) return false;
        if (qwen3_tts.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::Qwen3TtsLoadOptions qopts;
        qopts.use_vulkan     = use_gpu_for_qwen3_tts();
        qopts.gpu_device     = load_opts.gpu_device;
        qopts.cpu_threads    = load_opts.cpu_threads;
        qopts.shared_backend = qopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        qopts.shared_allocr  = qopts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!qwen3_tts.load(qwen3_tts_path, qwen3_dec_path, qopts, err)) return false;
        if (qwen3_tts_speakers_cache.empty()) qwen3_tts_speakers_cache = qwen3_tts.list_speakers();
        qwen3_tts_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Qwen3-TTS-12Hz (%s, quant=%s) in %.0f ms\n",
                     qwen3_tts.backend_name().c_str(), qwen3_tts.config().quant.c_str(), ms);
        return true;
    }

    bool ensure_kokoro_loaded_locked(std::string * err = nullptr) {
        if (!has_kokoro() || kokoro.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::KokoroLoadOptions kopts;
        kopts.use_vulkan     = use_gpu_for_tts();
        kopts.gpu_device     = load_opts.gpu_device;
        kopts.cpu_threads    = load_opts.cpu_threads;
        kopts.shared_backend = kopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        kopts.shared_allocr  = kopts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!kokoro.load(kokoro_path, kopts, err)) return false;
        if (kokoro_voices_cache.empty()) kokoro_voices_cache = kokoro.voices();
        kokoro_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke Kokoro-82M (%s) in %.0f ms\n",
                     kopts.use_vulkan ? "GPU" : "CPU", ms);
        return true;
    }

    bool ensure_omnivoice_loaded_locked(std::string * err = nullptr) {
        if (!has_omnivoice()) return false;
        if (!ensure_dac_loaded_locked(err)) return false; // Ensures shared 43 MiB HiggsDAC is hot (without waking 311 MiB Reverb!)
        if (omnivoice.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        auto oopts = load_opts;
        oopts.use_vulkan     = use_gpu_for_tts();
        oopts.shared_backend = oopts.use_vulkan ? ensure_gpu_backend_locked() : nullptr;
        oopts.shared_allocr  = oopts.use_vulkan ? shared_gpu_allocr() : nullptr;
        if (!omnivoice.load(omnivoice_path, oopts, err)) return false;
        omnivoice_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke OmniVoice (%s, shared HiggsDAC) in %.0f ms\n",
                     oopts.use_vulkan ? "GPU" : "CPU", ms);
        return true;
    }

    bool ensure_lazy_whisper_loaded_locked(std::string * err = nullptr) {
        if (!has_lazy_whisper()) return false;
        if (lazy_whisper_stt.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const bool stt_gpu = use_gpu_for_stt();
        llama_voice::WhisperLoadOptions wopts;
        wopts.use_vulkan     = stt_gpu;
        wopts.gpu_device     = load_opts.gpu_device;
        wopts.cpu_threads    = load_opts.cpu_threads;
        wopts.shared_backend = stt_gpu ? ensure_gpu_backend_locked() : nullptr;
        if (!lazy_whisper_stt.load(lazy_whisper_stt_path, wopts, err)) return false;
        lazy_whisper_last_used_ms.store(now_ms());
        llama_voice::platform::trim_heap();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke fallback Whisper STT (%s) in %.0f ms\n",
                     stt_gpu ? "GPU" : "CPU", ms);
        return true;
    }

    bool voice_prefers_omnivoice(const std::string & voice_name) const {
        if (!omni_voices_all && omni_voices_list.empty()) return false;
        const std::string eff = voice_name.empty() ? default_voice : voice_name;
        const std::string low = llama_voice::VoiceDirectives::to_lower_ascii(eff);
        // Always keep explicit *_fast presets on 8-step Reverb-TTS for ultra-low latency
        if (low.size() > 5 && low.compare(low.size() - 5, 5, "_fast") == 0) return false;
        if (omni_voices_all) return true;
        const std::string root = llama_voice::VoiceDirectives::to_lower_ascii(
            llama_voice::VoiceDirectives::split_voice_name(eff).root_base);
        for (const auto & v : omni_voices_list) {
            if (v == root || v == low) return true;
        }
        return false;
    }

    bool is_tts_restore_active(int restore_override = -1) const {
        if (!has_restorer()) return false;
        bool enable = tts_restore_enabled;
        if (restore_override == 0) enable = false;
        else if (restore_override == 1) enable = true;
        if (const char * ev = std::getenv("GGML_ARIFI_TTS_RESTORE")) {
            if (ev[0] == '0') enable = false;
            else if (ev[0] == '1') enable = true;
        }
        return enable;
    }

    // Apply Engine #15 LavaSR v2 neural studio mastering (~12-28 ms on Vulkan0, 0 MiB extra scratch)
    // to eliminate 24 kHz RVQ codec grain while preserving actor timbre below restorer_cutoff_hz!
    void apply_tts_restore_locked(std::vector<float> & audio_f32, uint32_t & sample_rate,
                                  int restore_override = -1, bool keep_48k = false) {
        if (audio_f32.empty() || sample_rate == 0 || !is_tts_restore_active(restore_override)) return;
        llama_voice::SpeechRestoreOptions ropts;
        // Preserve full 0..8.5 kHz actor voice harmonics on >= 22 kHz clean TTS (4 kHz is only for narrowband 8/16 kHz mics!)
        ropts.lr_cutoff_hz = (sample_rate >= 22050) ? tts_restorer_cutoff_hz : restorer_cutoff_hz;
        ropts.soft_limit   = true;
        auto rr = restorer.restore(audio_f32, sample_rate, ropts);
        if (rr.audio_48k.empty()) return;
        bool eff_keep_48k = keep_48k;
        if (const char * ev = std::getenv("GGML_ARIFI_TTS_RESTORE_48K")) {
            eff_keep_48k = (ev[0] != '0');
        }
        if (eff_keep_48k || sample_rate == rr.sample_rate) {
            audio_f32   = std::move(rr.audio_48k);
            sample_rate = rr.sample_rate;
        } else {
            audio_f32 = llama_voice::dsp::resample_sinc(rr.audio_48k, rr.sample_rate, sample_rate);
        }
    }

    bool should_route_to_omnivoice(
        const std::string & text,
        const std::string & explicit_lang,
        const std::string & instruct,
        const std::string & voice_name = {}) const {
        if (!has_omnivoice()) return false;
        if (is_omnivoice_zero_ref_voice(voice_name)) return true;
        if (voice_prefers_omnivoice(voice_name)) return true;
        if (!llama_voice::VoiceDirectives::normalize_omnivoice_instruct(instruct).empty()) return true;
        const std::string norm_ov = llama_voice::VoiceDirectives::normalize_tts_language(explicit_lang);
        if (!norm_ov.empty()) {
            if (omnivoice_prefer_fr && norm_ov == "fr") return true;
            if (!llama_voice::VoiceDirectives::is_reverb_native_language(norm_ov)) return true;
        }
        const std::string det = llama_voice::VoiceDirectives::detect_tts_language(text, norm_ov.empty() ? "en" : norm_ov);
        if (omnivoice_prefer_fr && det == "fr") return true;
        return !llama_voice::VoiceDirectives::is_reverb_native_language(det);
    }

    static std::string canonical_stt_lang(const std::string & req_lang) {
        std::string l = llama_voice::VoiceDirectives::to_lower_ascii(llama_voice::VoiceDirectives::trim(req_lang));
        if (l.empty() || l == "auto") return l;
        const size_t dash = l.find_first_of("-_");
        if (dash != std::string::npos) l = l.substr(0, dash);
        if (l == "ron" || l == "rum" || l == "romanian") return "ro";
        if (l == "bos" || l == "bosnian" || l == "bosanski") return "bs";
        if (l == "hrv" || l == "croatian" || l == "hrvatski" || l == "hbs" || l == "sh") return "hr";
        if (l == "srp" || l == "serbian" || l == "srpski") return "sr";
        if (l == "arb" || l == "arz" || l == "apc" || l == "afb" || l == "ary" || l == "arabic") return "ar";
        return l;
    }

    bool should_use_lazy_whisper_for_lang(const std::string & req_lang) const {
        if (!has_lazy_whisper() || !stt_is_cohere || req_lang.empty()) return false;
        const std::string l = canonical_stt_lang(req_lang);
        if (l.empty() || l == "auto") return false;
        if (cohere_stt.is_loaded()) {
            return cohere_stt.config().lang_to_id.find(l) == cohere_stt.config().lang_to_id.end();
        }
        // Known Cohere Transcribe 2.0 14-language set
        static const char * const kCohereLangs[] = {
            "ar","de","el","en","es","fr","it","ja","ko","nl","pl","pt","vi","zh", nullptr
        };
        for (size_t i = 0; kCohereLangs[i]; ++i) {
            if (l == kCohereLangs[i]) return false;
        }
        return true;
    }

    static void parse_hotwords_text(const std::string & raw, std::vector<std::pair<std::string, float>> & out) {
        auto parsed = llama_voice::parse_hotwords_spec(raw);
        for (auto & kv : parsed) {
            if (kv.first.size() >= 2) out.push_back(std::move(kv));
        }
    }

    void apply_weighted_hotwords_locked(const std::vector<std::pair<std::string, float>> & hw) {
        if (stt_is_cohere) {
            if (cohere_stt.is_loaded()) cohere_stt.set_weighted_hotwords(hw);
        } else if (stt_is_whisper) {
            if (whisper_stt.is_loaded()) whisper_stt.set_weighted_hotwords(hw);
        } else if (stt.is_loaded()) {
            stt.set_decode_options(stt_decode_opts);
            std::vector<std::string> plain;
            plain.reserve(hw.size());
            for (const auto & [term, _] : hw) plain.push_back(term);
            stt.set_hotwords(plain);
        }
    }

    void refresh_hotwords_locked(bool force = false) {
        const bool loaded = stt_is_cohere ? cohere_stt.is_loaded()
                                          : (stt_is_whisper ? whisper_stt.is_loaded() : stt.is_loaded());
        if (!loaded) return;
        if (stt_hotwords_file.empty()) {
            if (force) apply_weighted_hotwords_locked(stt_base_hotwords);
            return;
        }
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(stt_hotwords_file, ec);
        if (ec) {
            if (force) apply_weighted_hotwords_locked(stt_base_hotwords);
            return;
        }
        if (!force && stt_hotwords_has_mtime && mt == stt_hotwords_mtime) return;
        auto merged = stt_base_hotwords;
        auto from_file = llama_voice::parse_hotwords_file(stt_hotwords_file);
        for (auto & kv : from_file) {
            if (kv.first.size() >= 2) merged.push_back(std::move(kv));
        }
        apply_weighted_hotwords_locked(merged);
        stt_hotwords_mtime     = mt;
        stt_hotwords_has_mtime = true;
        std::fprintf(stderr, "[STT] Loaded %zu dynamic hotword(s) from %s (beam=%d, boost=%.2f)\n",
                     stt_hotword_count(), stt_hotwords_file.c_str(),
                     stt_decode_opts.beam_size, stt_decode_opts.hotword_boost);
    }

    void refresh_pronunciations_locked(bool force = false) {
        if (pronunciations_file.empty()) return;
        std::lock_guard<std::mutex> plk(pronunciations_mu);
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(pronunciations_file, ec);
        if (ec) return;
        if (!force && pronunciations_has_mtime && mt == pronunciations_mtime) return;
        std::string perr;
        if (llama_voice::PronunciationLexicon::global().load_from_file(pronunciations_file, &perr)) {
            pronunciations_mtime     = mt;
            pronunciations_has_mtime = true;
            std::fprintf(stderr, "[TTS] Loaded %zu custom pronunciation rule(s) from %s\n",
                         llama_voice::PronunciationLexicon::global().size(), pronunciations_file.c_str());
        } else {
            std::fprintf(stderr, "[TTS] Failed reloading %s: %s\n", pronunciations_file.c_str(), perr.c_str());
        }
    }

    bool ensure_stt_loaded_locked(std::string * err = nullptr) {
        if (!has_stt()) return true;
        if (stt_is_cohere && cohere_stt.is_loaded()) {
            refresh_hotwords_locked(false);
            return true;
        }
        if (stt_is_whisper && whisper_stt.is_loaded()) {
            refresh_hotwords_locked(false);
            return true;
        }
        if (stt_is_moonshine() && stt.is_loaded()) {
            refresh_hotwords_locked(false);
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool stt_gpu = use_gpu_for_stt();
        if (stt_is_cohere) {
            llama_voice::CohereAsrLoadOptions copts;
            copts.use_vulkan     = stt_gpu;
            copts.gpu_device     = load_opts.gpu_device;
            copts.cpu_threads    = load_opts.cpu_threads;
            copts.shared_backend = stt_gpu ? ensure_gpu_backend_locked() : nullptr;
            copts.shared_allocr  = stt_gpu ? shared_gpu_allocr() : nullptr;
            copts.load_align     = stt_load_align;
            if (!cohere_stt.load(stt_path, copts, err)) return false;
            refresh_hotwords_locked(true);
        } else if (stt_is_whisper) {
            llama_voice::WhisperLoadOptions wopts;
            wopts.use_vulkan     = stt_gpu;
            wopts.gpu_device     = load_opts.gpu_device;
            wopts.cpu_threads    = load_opts.cpu_threads;
            wopts.shared_backend = stt_gpu ? ensure_gpu_backend_locked() : nullptr;
            if (!whisper_stt.load(stt_path, wopts, err)) return false;
            refresh_hotwords_locked(true);
        } else {
            llama_voice::MoonshineLoadOptions mopts;
            mopts.use_vulkan     = stt_gpu;
            mopts.gpu_device     = load_opts.gpu_device;
            mopts.cpu_threads    = load_opts.cpu_threads;
            mopts.shared_backend = stt_gpu ? ensure_gpu_backend_locked() : nullptr;
            mopts.shared_allocr  = stt_gpu ? shared_gpu_allocr() : nullptr;
            if (!stt.load(stt_path, mopts, err)) return false;
            refresh_hotwords_locked(true);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const char * nm = stt_is_cohere ? "Cohere-Transcribe-2.0" : (stt_is_whisper ? "Whisper" : "Moonshine");
        std::fprintf(stderr, "[Server] Lazy-woke %s STT in %.0f ms\n", nm, ms);
        return true;
    }

    bool ensure_isolator_loaded_locked(std::string * err = nullptr) {
        if (!has_isolator()) return true;
        if (isolator_is_dpdfnet) {
            // Pure-CPU 0-VRAM DPDFNet stays hot 24/7; never touches or wakes the GPU!
            if (dpdfnet.is_loaded()) return true;
            if (!dpdfnet.load(isolator_path, err)) return false;
            dpdfnet_stream_state = dpdfnet.make_state();
            return true;
        }
        if (voice_isolator.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::VoiceIsolatorLoadOptions iopts;
        iopts.use_vulkan     = load_opts.use_vulkan;
        iopts.gpu_device     = load_opts.gpu_device;
        iopts.cpu_threads    = load_opts.cpu_threads;
        iopts.shared_backend = ensure_gpu_backend_locked();
        if (!voice_isolator.load(isolator_path, iopts, err)) return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke VoiceIsolator in %.0f ms\n", ms);
        return true;
    }

    bool ensure_omni_loaded_locked(std::string * err = nullptr) {
        if (!has_omni() || omni.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        llama_voice::OmniLoadOptions oopts;
        oopts.use_vulkan     = load_opts.use_vulkan;
        oopts.gpu_device     = load_opts.gpu_device;
        oopts.cpu_threads    = load_opts.cpu_threads;
        oopts.shared_backend = ensure_gpu_backend_locked();
        if (!omni.load(omni_path, oopts, err)) return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke LFM3-Omni in %.0f ms\n", ms);
        return true;
    }

    bool ensure_speaker_id_loaded_locked(std::string * err = nullptr) {
        if (!has_speaker_id() || speaker_id.is_loaded()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const bool spk_gpu = use_gpu_for_speaker_id();
        llama_voice::SpeakerIdLoadOptions sopts_id;
        sopts_id.use_vulkan     = spk_gpu;
        sopts_id.gpu_device     = load_opts.gpu_device;
        sopts_id.cpu_threads    = load_opts.cpu_threads;
        sopts_id.shared_backend = spk_gpu ? ensure_gpu_backend_locked() : nullptr;
        sopts_id.shared_allocr  = spk_gpu ? shared_gpu_allocr() : nullptr;
        if (!speaker_id.load(speaker_id_path, sopts_id, err)) return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[Server] Lazy-woke SpeakerID (%s, %zu enrolled) in %.0f ms\n",
                     spk_gpu ? "GPU" : "CPU", speaker_id.gallery_size(), ms);
        return true;
    }

    int resolve_sampler_seed(int cfg_seed) {
        if (cfg_seed > 0) return cfg_seed;
        const uint32_t seq = synth_seed_counter.fetch_add(1, std::memory_order_relaxed);
        return static_cast<int>(((seq * 2654435761u) & 0x7ffffffeu) | 1u);
    }

    bool resolve_voice_with_mood_locked(
        const std::string & requested,
        const std::string & mood,
        VoiceEntry &        out,
        bool *              used_dedicated_mood = nullptr) const {
        if (used_dedicated_mood) *used_dedicated_mood = false;
        if (voices.empty()) return false;
        const std::string eff_req = requested.empty() ? default_voice : requested;
        if (!mood.empty() && !llama_voice::VoiceDirectives::is_reset_mood(mood)) {
            for (const auto & cand : llama_voice::VoiceDirectives::candidate_voice_keys(eff_req, mood)) {
                auto it = voices.find(cand);
                if (it != voices.end()) {
                    out = it->second;
                    if (used_dedicated_mood) {
                        *used_dedicated_mood = llama_voice::VoiceDirectives::matches_explicit_mood(cand, mood);
                    }
                    return true;
                }
            }
        }
        return resolve_voice_locked(requested, out);
    }

    std::string voice_moods_summary_json_locked() const {
        std::map<std::string, std::vector<std::string>> moods_by_base;
        for (const auto & [k, _v] : voices) {
            const auto sp = llama_voice::VoiceDirectives::split_voice_name(k);
            if (sp.root_base.empty() || sp.explicit_mood.empty()) continue;
            auto & vec = moods_by_base[sp.root_base];
            if (std::find(vec.begin(), vec.end(), sp.explicit_mood) == vec.end()) {
                vec.push_back(sp.explicit_mood);
            }
        }
        std::ostringstream js;
        js << "{";
        bool fv = true;
        for (const auto & [b, ms] : moods_by_base) {
            if (!fv) js << ",";
            fv = false;
            js << "\"" << b << "\":[";
            for (size_t i = 0; i < ms.size(); ++i) {
                if (i > 0) js << ",";
                js << "\"" << ms[i] << "\"";
            }
            js << "]";
        }
        js << "}";
        return js.str();
    }

    bool try_pick_cue_pcm_locked(
        const std::string &    voice_name,
        const std::string &    cue_name,
        std::vector<int16_t> & out_pcm) {
        std::lock_guard<std::mutex> lk(synth_mu);
        const std::string eff = voice_name.empty() ? default_voice : voice_name;
        const std::string root_base = llama_voice::VoiceDirectives::split_voice_name(eff).root_base;
        const auto * cue_f = cue_lib.pick_next(root_base, cue_name);
        if (!cue_f || cue_f->empty()) return false;
        llama_voice::dsp::StudioFxChain::float_to_pcm16(*cue_f, out_pcm);
        return !out_pcm.empty();
    }

    llama_voice::SynthesisResult synthesize_segments_locked(
        std::span<const llama_voice::VoiceSegment> segments,
        const std::string &                        voice_name,
        const llama_voice::SynthesisOptions *      override_opts        = nullptr,
        bool                                       skip_final_tail_fade = false,
        int                                        forced_seed          = 0,
        bool                                       keep_48k             = false) {
        std::lock_guard<std::mutex> lk(synth_mu);
        const auto t0 = std::chrono::steady_clock::now();
        VoiceEntry base_entry;
        if (!resolve_voice_locked(voice_name, base_entry)) {
            throw std::runtime_error("No Reverb-TTS voices loaded (pass --voice or clone via POST /v1/audio/voices/clone)");
        }
        const std::string eff_voice = voice_name.empty() ? default_voice : voice_name;
        const std::string root_base = llama_voice::VoiceDirectives::split_voice_name(eff_voice).root_base;

        // Fold unbacked [hmm] cues natively into adjacent speech so Reverb-TTS speaks "Hmm..."
        // organically in one unbroken voice pass, and preserve OmniVoice native non-verbal tags
        // ([laughter], [sigh], etc.) when the upcoming segment routes to OmniVoice.
        std::vector<llama_voice::VoiceSegment> eff_segments;
        eff_segments.reserve(segments.size());
        std::string pending_spoken_prefix;
        for (size_t si = 0; si < segments.size(); ++si) {
            const auto & seg = segments[si];
            if (seg.kind == llama_voice::VoiceSegment::Kind::Cue && !cue_lib.has_cue(root_base, seg.text)) {
                if (seg.text == "hmm") {
                    pending_spoken_prefix += "Hmm... ";
                } else if (has_omnivoice()) {
                    const std::string mapped = (seg.text == "laugh") ? std::string("laughter") : seg.text;
                    if (llama_voice::VoiceDirectives::is_omnivoice_native_nonverbal_tag(mapped)) {
                        bool next_is_omni = is_omnivoice_zero_ref_voice(voice_name);
                        for (size_t nj = si + 1; !next_is_omni && nj < segments.size(); ++nj) {
                            if (segments[nj].kind == llama_voice::VoiceSegment::Kind::Text &&
                                llama_voice::StreamChunker::has_speech_chars(segments[nj].text)) {
                                const std::string nl = !segments[nj].language.empty()
                                    ? segments[nj].language
                                    : (override_opts ? override_opts->language : std::string{});
                                const std::string ni = !segments[nj].instruct.empty()
                                    ? segments[nj].instruct
                                    : (override_opts ? override_opts->sampler.instruct : std::string{});
                                next_is_omni = should_route_to_omnivoice(segments[nj].text, nl, ni, voice_name);
                                break;
                            }
                        }
                        if (next_is_omni) {
                            pending_spoken_prefix += "[" + mapped + "] ";
                        }
                    }
                }
                continue;
            }
            if (seg.kind == llama_voice::VoiceSegment::Kind::Text &&
                llama_voice::StreamChunker::has_speech_chars(seg.text)) {
                auto copy = seg;
                if (!pending_spoken_prefix.empty()) {
                    copy.text = pending_spoken_prefix + copy.text;
                    pending_spoken_prefix.clear();
                }
                eff_segments.push_back(std::move(copy));
                continue;
            }
            eff_segments.push_back(seg);
        }

        llama_voice::SynthesisResult res;
        res.sample_rate = 24000;
        bool need_reverb = false;
        for (const auto & seg : eff_segments) {
            if (seg.kind == llama_voice::VoiceSegment::Kind::Text &&
                llama_voice::StreamChunker::has_speech_chars(seg.text)) {
                need_reverb = true;
                break;
            }
        }
        if (need_reverb) {
            std::string err;
            if (!ensure_dac_loaded_locked(&err)) {
                throw std::runtime_error("Failed to reload shared HiggsDAC after idle sleep: " + err);
            }
            refresh_pronunciations_locked(false);
            res.sample_rate = pipeline.vocoder().config().sample_rate;
        }

        bool last_was_cue = false;
        bool last_was_breathy_cue = false;
        for (size_t seg_idx = 0; seg_idx < eff_segments.size(); ++seg_idx) {
            const auto & seg = eff_segments[seg_idx];
            const bool is_last_seg = (seg_idx + 1 == eff_segments.size());
            if (seg.kind == llama_voice::VoiceSegment::Kind::Pause) {
                const size_t n_pad = static_cast<size_t>((static_cast<uint64_t>(std::clamp(seg.pause_ms, 50, 1500)) * res.sample_rate) / 1000u);
                std::vector<float> pause_buf(n_pad, 0.0f);
                llama_voice::dsp::StudioFxChain::join_with_room_air(
                    res.audio_f32, pause_buf, static_cast<float>(res.sample_rate), 0.0f, 20.0f);
                last_was_cue = false;
                last_was_breathy_cue = false;
            } else if (seg.kind == llama_voice::VoiceSegment::Kind::Cue) {
                const auto * cue_f = cue_lib.pick_next(root_base, seg.text);
                if (cue_f && !cue_f->empty()) {
                    const bool breathy = (seg.text == "sigh" || seg.text == "gasp");
                    llama_voice::dsp::StudioFxChain::join_with_room_air(
                        res.audio_f32, *cue_f, static_cast<float>(res.sample_rate),
                        0.0f, breathy ? 30.0f : 24.0f);
                    last_was_cue = true;
                    last_was_breathy_cue = breathy;
                }
            } else if (seg.kind == llama_voice::VoiceSegment::Kind::Text &&
                       llama_voice::StreamChunker::has_speech_chars(seg.text)) {
                VoiceEntry seg_entry;
                bool used_dedicated_mood = false;
                const bool steady_expr = (seg.expressiveness == "steady");
                const std::string eff_mood = steady_expr ? std::string{} : seg.mood;
                if (!resolve_voice_with_mood_locked(voice_name, eff_mood, seg_entry, &used_dedicated_mood)) {
                    seg_entry = base_entry;
                }
                llama_voice::SynthesisOptions opts = override_opts ? *override_opts : seg_entry.defaults;
                opts.sampler.seed  = (forced_seed > 0) ? forced_seed : resolve_sampler_seed(opts.sampler.seed);
                if (!seg.language.empty()) {
                    opts.language = seg.language;
                }
                if (!seg.instruct.empty()) {
                    opts.sampler.instruct = seg.instruct;
                }
                // Expressiveness modulates mood contrast & diffusion prosody temperature cleanly:
                // - steady: stays on base voice with calm uniform unmasking (pos_temp 3.5)
                // - balanced: dedicated mood subprofile at natural 1.0x pace (default)
                // - expressive: dedicated mood subprofile + lively pace/prosody contrast
                // Optional per-voice .expr.json overrides allow poised voices (e.g. Jarvis) to stay
                // crisp without changing global expressive defaults for theatrical voices (e.g. Joker).
                const auto & ecfg = seg_entry.profile.expr_cfg;
                const float spd_scale = llama_voice::VoiceDirectives::expressive_speed_scale(
                    seg.expressiveness, eff_mood, used_dedicated_mood);
                const float spd_min = (ecfg.expressive_speed_min > 0.0f) ? ecfg.expressive_speed_min : 0.80f;
                const float spd_max = (ecfg.expressive_speed_max > 0.0f) ? ecfg.expressive_speed_max : 1.25f;
                opts.sampler.speed = std::clamp(opts.sampler.speed * spd_scale, spd_min, spd_max);
                const std::string norm_expr = llama_voice::VoiceDirectives::normalize_expressiveness(seg.expressiveness);
                if (norm_expr == "steady" && ecfg.steady_pos_temp > 0.0f) {
                    opts.sampler.position_temperature = ecfg.steady_pos_temp;
                } else if (norm_expr == "expressive" && ecfg.expressive_pos_temp > 0.0f) {
                    opts.sampler.position_temperature = ecfg.expressive_pos_temp;
                } else if ((norm_expr.empty() || norm_expr == "balanced") && ecfg.balanced_pos_temp > 0.0f) {
                    opts.sampler.position_temperature = ecfg.balanced_pos_temp;
                } else {
                    opts.sampler.position_temperature = llama_voice::VoiceDirectives::expressive_position_temperature(
                        seg.expressiveness, eff_mood, opts.sampler.position_temperature);
                }
                llama_voice::SynthesisResult sub;
                if (should_route_to_omnivoice(seg.text, opts.language, opts.sampler.instruct, voice_name)) {
                    std::string oerr;
                    if (ensure_omnivoice_loaded_locked(&oerr)) {
                        const std::string ov_l = llama_voice::VoiceDirectives::normalize_tts_language(opts.language);
                        const std::string det_l = ov_l.empty()
                            ? llama_voice::VoiceDirectives::detect_tts_language(seg.text, "en")
                            : ov_l;
                        sub = llama_voice::ReverbTtsModel::synthesize_with_dac(
                            omnivoice, pipeline.vocoder_mut(), seg.text, seg_entry.profile, opts);
                        omnivoice_last_used_ms.store(now_ms());
                        std::fprintf(stderr, "[Server] OmniVoice synth voice=%s lang=%s chars=%zu -> %.2fs in %.1f ms\n",
                                     voice_name.c_str(), det_l.c_str(), seg.text.size(),
                                     static_cast<double>(sub.audio_f32.size()) / static_cast<double>(std::max<uint32_t>(1, sub.sample_rate)),
                                     sub.total_ms);
                    } else {
                        std::fprintf(stderr, "[Server] OmniVoice load fallback to Reverb-TTS: %s\n", oerr.c_str());
                        std::string rerr;
                        if (!ensure_reverb_loaded_locked(&rerr)) throw std::runtime_error("Reverb-TTS fallback load failed: " + rerr);
                        sub = pipeline.synthesize(seg.text, seg_entry.profile, opts);
                        reverb_last_used_ms.store(now_ms());
                    }
                } else {
                    std::string rerr;
                    if (!ensure_reverb_loaded_locked(&rerr)) throw std::runtime_error("Reverb-TTS lazy load failed: " + rerr);
                    sub = pipeline.synthesize(seg.text, seg_entry.profile, opts);
                    reverb_last_used_ms.store(now_ms());
                }
                res.sample_rate = sub.sample_rate;
                if (!sub.audio_f32.empty()) {
                    // Preserve natural decay tail (180 ms on final segment so cinema room ambiance dissolves
                    // smoothly; 65 ms on internal segments before cues/pauses) + 28 ms breath lead-in, and
                    // gently level active speech RMS to -19.6 dBFS so all personas stay balanced without pumping.
                    const float trail_ms = is_last_seg ? 180.0f : 65.0f;
                    llama_voice::dsp::StudioFxChain::trim_edge_silence(
                        sub.audio_f32, static_cast<float>(res.sample_rate), 0.006f, 28.0f, trail_ms);
                    llama_voice::dsp::StudioFxChain::level_speech_rms(
                        sub.audio_f32, 0.105f, 6.0f, -5.0f, 0.85f);
                    if (res.audio_f32.empty()) {
                        res.audio_f32.insert(res.audio_f32.end(), sub.audio_f32.begin(), sub.audio_f32.end());
                    } else if (last_was_breathy_cue) {
                        llama_voice::dsp::StudioFxChain::join_with_room_air(
                            res.audio_f32, sub.audio_f32, static_cast<float>(res.sample_rate), 0.0f, 40.0f);
                    } else if (last_was_cue) {
                        // Direct gentle equal-power overlap from cue tail into breath lead-in (no fake noise gap).
                        llama_voice::dsp::StudioFxChain::join_with_room_air(
                            res.audio_f32, sub.audio_f32, static_cast<float>(res.sample_rate), 0.0f, 28.0f);
                    } else {
                        llama_voice::dsp::StudioFxChain::join_with_room_air(
                            res.audio_f32, sub.audio_f32, static_cast<float>(res.sample_rate), 25.0f, 28.0f);
                    }
                }
                res.llm_stats.tokenize_ms   += sub.llm_stats.tokenize_ms;
                res.llm_stats.prefill_ms    += sub.llm_stats.prefill_ms;
                res.llm_stats.main_steps_ms += sub.llm_stats.main_steps_ms;
                res.llm_stats.polish_ms     += sub.llm_stats.polish_ms;
                res.llm_stats.sampler_ms    += sub.llm_stats.sampler_ms;
                res.llm_stats.total_ms      += sub.llm_stats.total_ms;
                res.llm_stats.prefix_tokens  = sub.llm_stats.prefix_tokens;
                res.llm_stats.target_frames += sub.llm_stats.target_frames;
                res.llm_stats.steps          = sub.llm_stats.steps;
                res.dac_stats.graph_build_ms += sub.dac_stats.graph_build_ms;
                res.dac_stats.compute_ms     += sub.dac_stats.compute_ms;
                res.dac_stats.total_ms       += sub.dac_stats.total_ms;
                res.dac_stats.n_frames       += sub.dac_stats.n_frames;
                res.dac_stats.n_samples      += sub.dac_stats.n_samples;
                res.dsp_ms                   += sub.dsp_ms;
                last_was_cue = false;
                last_was_breathy_cue = false;
            }
        }
        if (!res.audio_f32.empty()) {
            apply_tts_restore_locked(res.audio_f32, res.sample_rate, -1, keep_48k);
            llama_voice::dsp::StudioFxChain::level_speech_rms(
                res.audio_f32, 0.105f, 6.0f, -5.0f, 0.85f);
            if (skip_final_tail_fade) {
                llama_voice::dsp::StudioFxChain::apply_edge_fades(
                    res.audio_f32, static_cast<float>(res.sample_rate), 6.0f, 0.0f);
            } else {
                llama_voice::dsp::StudioFxChain::apply_smooth_tail_fade(
                    res.audio_f32, static_cast<float>(res.sample_rate), 6.0f, 120.0f, 200.0f);
            }
        }
        llama_voice::dsp::StudioFxChain::float_to_pcm16(res.audio_f32, res.audio_pcm16);
        res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        return res;
    }

    llama_voice::SynthesisResult synthesize_locked(
        const std::string &                 text,
        const std::string &                 voice_name,
        const llama_voice::SynthesisOptions * override_opts      = nullptr,
        const std::string *                 active_mood_in       = nullptr,
        std::string *                       active_mood_out      = nullptr,
        const std::string *                 active_expr_in       = nullptr,
        std::string *                       active_expr_out      = nullptr,
        const std::string *                 active_lang_in       = nullptr,
        std::string *                       active_lang_out      = nullptr,
        bool                                skip_final_tail_fade = false,
        int                                 forced_seed          = 0,
        bool                                keep_48k             = false) {
        const std::string init_mood = active_mood_in ? *active_mood_in : std::string{};
        const std::string init_expr = active_expr_in ? *active_expr_in : std::string{};
        const std::string init_lang = (active_lang_in && !active_lang_in->empty())
            ? *active_lang_in
            : (override_opts ? override_opts->language : std::string{});
        const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, init_mood, init_expr, init_lang);
        if (active_mood_out) *active_mood_out = parsed.final_mood;
        if (active_expr_out) *active_expr_out = parsed.final_expressiveness;
        if (active_lang_out) *active_lang_out = parsed.final_language;
        if (parsed.had_directives || !init_mood.empty() || !init_expr.empty() || !init_lang.empty()) {
            return synthesize_segments_locked(parsed.segments, voice_name, override_opts, skip_final_tail_fade, forced_seed, keep_48k);
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        VoiceEntry entry;
        if (!resolve_voice_locked(voice_name, entry)) {
            throw std::runtime_error("No Reverb-TTS voices loaded (pass --voice or clone via POST /v1/audio/voices/clone)");
        }
        llama_voice::SynthesisOptions opts = override_opts ? *override_opts : entry.defaults;
        opts.sampler.seed = (forced_seed > 0) ? forced_seed : resolve_sampler_seed(opts.sampler.seed);
        std::string err;
        if (!ensure_dac_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload shared HiggsDAC after idle sleep: " + err);
        }
        refresh_pronunciations_locked(false);
        llama_voice::SynthesisResult res;
        if (should_route_to_omnivoice(text, opts.language, opts.sampler.instruct, voice_name)) {
            std::string oerr;
            if (ensure_omnivoice_loaded_locked(&oerr)) {
                const std::string ov_l = llama_voice::VoiceDirectives::normalize_tts_language(opts.language);
                const std::string det_l = ov_l.empty()
                    ? llama_voice::VoiceDirectives::detect_tts_language(text, "en")
                    : ov_l;
                res = llama_voice::ReverbTtsModel::synthesize_with_dac(
                    omnivoice, pipeline.vocoder_mut(), text, entry.profile, opts);
                omnivoice_last_used_ms.store(now_ms());
                std::fprintf(stderr, "[Server] OmniVoice synth voice=%s lang=%s chars=%zu -> %.2fs in %.1f ms\n",
                             voice_name.c_str(), det_l.c_str(), text.size(),
                             static_cast<double>(res.audio_f32.size()) / static_cast<double>(std::max<uint32_t>(1, res.sample_rate)),
                             res.total_ms);
            } else {
                std::fprintf(stderr, "[Server] OmniVoice load fallback to Reverb-TTS: %s\n", oerr.c_str());
                if (!ensure_reverb_loaded_locked(&err)) throw std::runtime_error("Failed to load Reverb-TTS: " + err);
                res = pipeline.synthesize(text, entry.profile, opts);
                reverb_last_used_ms.store(now_ms());
            }
        } else {
            if (!ensure_reverb_loaded_locked(&err)) throw std::runtime_error("Failed to load Reverb-TTS: " + err);
            res = pipeline.synthesize(text, entry.profile, opts);
            reverb_last_used_ms.store(now_ms());
        }
        if (!res.audio_f32.empty()) {
            llama_voice::dsp::StudioFxChain::trim_edge_silence(
                res.audio_f32, static_cast<float>(res.sample_rate), 0.006f, 28.0f, 180.0f);
            apply_tts_restore_locked(res.audio_f32, res.sample_rate, -1, keep_48k);
            llama_voice::dsp::StudioFxChain::level_speech_rms(
                res.audio_f32, 0.105f, 6.0f, -5.0f, 0.85f);
            if (skip_final_tail_fade) {
                llama_voice::dsp::StudioFxChain::apply_edge_fades(
                    res.audio_f32, static_cast<float>(res.sample_rate), 6.0f, 0.0f);
            } else {
                llama_voice::dsp::StudioFxChain::apply_smooth_tail_fade(
                    res.audio_f32, static_cast<float>(res.sample_rate), 6.0f, 120.0f, 200.0f);
            }
            llama_voice::dsp::StudioFxChain::float_to_pcm16(res.audio_f32, res.audio_pcm16);
        }
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        touch_active_turn(8000);
        return res;
    }

    bool synthesize_streaming_locked(
        const std::string &                                           text,
        const std::string &                                           voice_name,
        const llama_voice::SynthesisOptions *                         override_opts,
        const std::function<bool(std::span<const int16_t>, uint32_t)> & on_pcm_chunk,
        llama_voice::SynthesisResult *                                out_stats = nullptr) {
        const std::string init_lang = override_opts ? override_opts->language : std::string{};
        const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", init_lang);
        if (parsed.had_directives) {
            auto res = synthesize_segments_locked(parsed.segments, voice_name, override_opts);
            const bool ok = (!res.audio_pcm16.empty() && on_pcm_chunk)
                ? on_pcm_chunk(res.audio_pcm16, res.sample_rate)
                : true;
            if (out_stats) *out_stats = std::move(res);
            return ok;
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        VoiceEntry entry;
        if (!resolve_voice_locked(voice_name, entry)) {
            throw std::runtime_error("No Reverb-TTS voices loaded (pass --voice or clone via POST /v1/audio/voices/clone)");
        }
        llama_voice::SynthesisOptions opts = override_opts ? *override_opts : entry.defaults;
        opts.sampler.seed = resolve_sampler_seed(opts.sampler.seed);
        std::string err;
        if (!ensure_dac_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload shared HiggsDAC after idle sleep: " + err);
        }
        refresh_pronunciations_locked(false);
        bool ok = false;
        if (should_route_to_omnivoice(text, opts.language, opts.sampler.instruct, voice_name)) {
            std::string oerr;
            if (ensure_omnivoice_loaded_locked(&oerr)) {
                const std::string ov_l = llama_voice::VoiceDirectives::normalize_tts_language(opts.language);
                const std::string det_l = ov_l.empty()
                    ? llama_voice::VoiceDirectives::detect_tts_language(text, "en")
                    : ov_l;
                ok = llama_voice::ReverbTtsModel::synthesize_streaming_with_dac(
                    omnivoice, pipeline.vocoder_mut(), text, entry.profile, opts, on_pcm_chunk, out_stats);
                omnivoice_last_used_ms.store(now_ms());
                std::fprintf(stderr, "[Server] OmniVoice stream voice=%s lang=%s chars=%zu ok=%d\n",
                             voice_name.c_str(), det_l.c_str(), text.size(), ok ? 1 : 0);
            } else {
                std::fprintf(stderr, "[Server] OmniVoice load fallback to Reverb-TTS: %s\n", oerr.c_str());
                if (!ensure_reverb_loaded_locked(&err)) throw std::runtime_error("Failed to load Reverb-TTS: " + err);
                ok = pipeline.synthesize_streaming(text, entry.profile, opts, on_pcm_chunk, out_stats);
                reverb_last_used_ms.store(now_ms());
            }
        } else {
            if (!ensure_reverb_loaded_locked(&err)) throw std::runtime_error("Failed to load Reverb-TTS: " + err);
            ok = pipeline.synthesize_streaming(text, entry.profile, opts, on_pcm_chunk, out_stats);
            reverb_last_used_ms.store(now_ms());
        }
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        return ok;
    }

    llama_voice::KaleSynthResult synthesize_kale_locked(
        const std::string & text,
        const llama_voice::KaleSynthOptions & opts) {
        const std::string clean = llama_voice::VoiceDirectives::strip_directives(text);
        if (clean.empty()) return {};
        std::lock_guard<std::mutex> lk(synth_mu);
        if (has_kale() && !kale.is_loaded()) {
            llama_voice::KaleLoadOptions kopts;
            kopts.cpu_threads = load_opts.cpu_threads;
            std::string err;
            if (!kale.load(kale_path, kopts, &err)) {
                throw std::runtime_error("Failed to reload Kale-Nano: " + err);
            }
        }
        // Kale-TTS is 100% CPU (0 VRAM): never wakes GPU models or resets GPU idle-sleep timer!
        refresh_pronunciations_locked(false);
        return kale.synthesize(clean, opts);
    }

    llama_voice::BreezeTtsSynthOptions prepare_breeze_options_locked(
        const std::string &                   text,
        const llama_voice::BreezeTtsSynthOptions & opts,
        std::string &                         out_clean) {
        const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", "", opts.instruct);
        out_clean = llama_voice::BreezeActorRouter::prepare_breeze_text(text, parsed);
        llama_voice::BreezeTtsSynthOptions eff = opts;
        const std::string raw_voice = eff.speaker;
        {
            std::string stripped = llama_voice::BreezeActorRouter::strip_breeze_prefix(raw_voice);
            if (llama_voice::BreezeActorRouter::is_breeze_speaker_slot(stripped)) {
                eff.speaker = stripped;
            } else {
                eff.speaker = "S0";
            }
        }
        if (eff.ref_wav_path.empty() && eff.ref_codes.empty()) {
            std::string rwav, rtxt;
            if (resolve_breeze_persona_ref_locked(raw_voice, rwav, rtxt)) {
                eff.ref_wav_path = std::move(rwav);
                if (eff.ref_text.empty()) eff.ref_text = std::move(rtxt);
            }
        }
        if (eff.instruct.empty() && !parsed.final_instruct.empty()) {
            eff.instruct = parsed.final_instruct;
        } else if (eff.instruct.empty() && !parsed.final_mood.empty()) {
            eff.instruct = llama_voice::BreezeActorRouter::mood_to_breeze_instruct(parsed.final_mood, raw_voice);
        } else if (eff.instruct.empty()) {
            eff.instruct = llama_voice::BreezeActorRouter::default_breeze_instruct(raw_voice);
        }
        const bool has_ref = (!eff.ref_wav_path.empty() || !eff.ref_codes.empty()) && !eff.ref_text.empty();
        // Keep Breeze-TTS-2 BigVGAN audio pure by default (do not force StudioFxChain EQ/compressor
        // from Reverb voice presets onto theatrical acting dynamics; callers can still pass studio_fx=true).
        const std::string low_raw = llama_voice::BreezeActorRouter::to_lower(llama_voice::BreezeActorRouter::trim(raw_voice));
        const bool is_brisk = low_raw.size() > 6 && low_raw.compare(low_raw.size() - 6, 6, "_brisk") == 0;
        const bool is_mild  = low_raw.size() > 5 && low_raw.compare(low_raw.size() - 5, 5, "_mild") == 0;
        if (is_brisk) {
            eff.temperature = std::min(eff.temperature, 0.82f);
            if (eff.instruct.empty()) {
                eff.instruct = "Speak at a crisp, brisk, efficient pace.";
            } else if (eff.instruct.find("brisk") == std::string::npos) {
                eff.instruct += " Keep a crisp, brisk pace.";
            }
        }
        llama_voice::BreezeActorRouter::apply_dual_cfg_defaults(
            eff.guidance_scale, eff.guidance_scale_ref, eff.guidance_scale_ins,
            has_ref, !eff.instruct.empty(), raw_voice);
        if (is_mild) {
            eff.temperature = std::min(eff.temperature, 0.85f);
            if (eff.guidance_scale_ins > 0.0f) eff.guidance_scale_ins *= 0.85f;
        }
        if (eff.seed == 0) {
            eff.seed = static_cast<uint32_t>(resolve_sampler_seed(0));
        }
        return eff;
    }

    llama_voice::BreezeTtsResult synthesize_breeze_tts_locked(
        const std::string & text,
        const llama_voice::BreezeTtsSynthOptions & opts,
        bool keep_48k = false) {
        std::lock_guard<std::mutex> lk(synth_mu);
        const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", "", "");
        const auto beats  = llama_voice::BreezeActorRouter::split_breeze_beats(text, parsed, opts.speaker, opts.instruct);
        if (beats.empty()) return {};
        std::string err;
        if (!ensure_breeze_tts_loaded_locked(&err)) {
            throw std::runtime_error("Failed to load Breeze-TTS-2: " + err);
        }
        refresh_pronunciations_locked(false);

        llama_voice::BreezeTtsResult res;
        if (beats.size() == 1) {
            std::string clean;
            const auto eff = prepare_breeze_options_locked(text, opts, clean);
            if (clean.empty()) return {};
            res = breeze_tts.synthesize(clean, eff);
        } else {
            const auto t_all0 = std::chrono::steady_clock::now();
            const uint32_t base_seed = (opts.seed == 0)
                ? static_cast<uint32_t>(resolve_sampler_seed(0))
                : opts.seed;
            for (size_t bi = 0; bi < beats.size(); ++bi) {
                llama_voice::BreezeTtsSynthOptions b_in = opts;
                b_in.instruct = beats[bi].instruct;
                b_in.seed     = base_seed + static_cast<uint32_t>(bi);
                std::string b_clean;
                const auto eff = prepare_breeze_options_locked(beats[bi].text, b_in, b_clean);
                if (b_clean.empty()) continue;
                auto sub = breeze_tts.synthesize(b_clean, eff);
                if (sub.audio.empty()) continue;
                res.sample_rate   = sub.sample_rate;
                res.mode          = sub.mode;
                res.cfg_branches  = std::max(res.cfg_branches, sub.cfg_branches);
                res.n_frames     += sub.n_frames;
                res.text_enc_ms  += sub.text_enc_ms;
                res.ref_enc_ms   += sub.ref_enc_ms;
                res.backbone_ms  += sub.backbone_ms;
                res.depth_ms     += sub.depth_ms;
                res.decode_ms    += sub.decode_ms;
                if (bi == 0) res.ttfa_ms = sub.ttfa_ms;

                const bool is_last = (bi + 1 == beats.size());
                llama_voice::dsp::StudioFxChain::trim_edge_silence(
                    sub.audio, static_cast<float>(sub.sample_rate), 0.005f, 20.0f, is_last ? 180.0f : 55.0f);
                if (res.audio.empty()) {
                    res.audio = std::move(sub.audio);
                } else {
                    if (beats[bi].pause_before_ms > 0) {
                        const size_t n_pad = static_cast<size_t>(
                            (static_cast<double>(beats[bi].pause_before_ms) * 0.001) * static_cast<double>(res.sample_rate));
                        if (n_pad > 0) {
                            std::vector<float> pbuf(n_pad, 0.0f);
                            llama_voice::dsp::StudioFxChain::join_with_room_air(
                                res.audio, pbuf, static_cast<float>(res.sample_rate), 0.0f, 18.0f);
                        }
                    }
                    llama_voice::dsp::StudioFxChain::join_with_room_air(
                        res.audio, sub.audio, static_cast<float>(res.sample_rate),
                        beats[bi].pause_before_ms > 0 ? 0.0f : 35.0f, 26.0f);
                }
            }
            res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        }
        // Opt-in globally via GGML_ARIFI_BREEZE_RESTORE=1, or automatically for clean narrator voices
        // (Atlas calmbaritone -> LavaSR v2 8.5 kHz -> 48 kHz + broadcast narrator EQ).
        // Raspy/breathy acting personas stay raw 24 kHz BigVGAN; GGML_ARIFI_BREEZE_RESTORE=0 disables all.
        const char * env_br = std::getenv("GGML_ARIFI_BREEZE_RESTORE");
        const bool breeze_restore_forced_off = (env_br && env_br[0] == '0');
        const bool breeze_restore_forced_on  = (env_br && env_br[0] == '1');
        const bool want_narrator_master = !breeze_restore_forced_off &&
            llama_voice::BreezeActorRouter::uses_narrator_mastering(opts.speaker);
        if ((breeze_restore_forced_on || want_narrator_master) && !res.audio.empty()) {
            llama_voice::dsp::StudioFxChain::trim_edge_silence(
                res.audio, static_cast<float>(res.sample_rate), 0.005f, 20.0f, 180.0f);
            apply_tts_restore_locked(res.audio, res.sample_rate, -1, keep_48k);
            if (want_narrator_master) {
                llama_voice::dsp::StudioFxChain fx(
                    llama_voice::dsp::StudioFxConfig::broadcast_narrator(static_cast<float>(res.sample_rate)));
                fx.process_inplace(res.audio);
                llama_voice::dsp::StudioFxChain::level_speech_rms(
                    res.audio, 0.165f, 4.0f, -4.0f, 0.90f);
            } else {
                llama_voice::dsp::StudioFxChain::level_speech_rms(
                    res.audio, 0.105f, 6.0f, -5.0f, 0.85f);
            }
            llama_voice::dsp::StudioFxChain::apply_smooth_tail_fade(
                res.audio, static_cast<float>(res.sample_rate), 6.0f, 120.0f, 200.0f);
        }
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        breeze_tts_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    llama_voice::BreezeTtsResult synthesize_breeze_tts_stream_locked(
        const std::string &                        text,
        const llama_voice::BreezeTtsSynthOptions & opts,
        const llama_voice::BreezeTtsModel::StreamCallback & on_chunk,
        int first_chunk_frames = -1,
        int chunk_frames       = 16,
        int left_halo_frames   = 25,
        bool restore_48k       = false) {
        std::lock_guard<std::mutex> lk(synth_mu);
        const auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", "", "");
        const auto beats  = llama_voice::BreezeActorRouter::split_breeze_beats(text, parsed, opts.speaker, opts.instruct);
        if (beats.empty()) return {};
        std::string err;
        if (!ensure_breeze_tts_loaded_locked(&err)) {
            throw std::runtime_error("Failed to load Breeze-TTS-2: " + err);
        }
        refresh_pronunciations_locked(false);

        const char * env_br = std::getenv("GGML_ARIFI_BREEZE_RESTORE");
        const bool breeze_restore_forced_off = (env_br && env_br[0] == '0');
        const bool want_narrator_master = !breeze_restore_forced_off &&
            llama_voice::BreezeActorRouter::uses_narrator_mastering(opts.speaker);
        const bool run_lavasr    = (restore_48k || want_narrator_master) && is_tts_restore_active();
        const bool do_stream_48k = restore_48k && is_tts_restore_active();
        constexpr size_t kHalo24k    = 960; // 40 ms @ 24 kHz warms Vocos depthwise convs + 1024-pt STFT
        constexpr size_t kDownHalo48 = 64;  // 1.33 ms @ 48 kHz keeps 48->24 kHz sinc chunk seam click-free
        std::vector<float> prev_tail_24k;
        std::vector<float> prev_fx_tail_48k;
        llama_voice::dsp::StudioFxChain narrator_fx(
            llama_voice::dsp::StudioFxConfig::broadcast_narrator(run_lavasr ? 48000.0f : 24000.0f));
        llama_voice::BreezeTtsModel::StreamCallback eff_cb = on_chunk;
        if ((run_lavasr || want_narrator_master) && on_chunk) {
            eff_cb = [&](std::span<const float> chunk_24k, bool is_final) -> bool {
                if (chunk_24k.empty()) return true;
                if (!run_lavasr) {
                    std::vector<float> tmp(chunk_24k.begin(), chunk_24k.end());
                    narrator_fx.process_inplace(tmp);
                    return on_chunk(tmp, is_final);
                }
                std::vector<float> padded;
                padded.reserve(prev_tail_24k.size() + chunk_24k.size());
                padded.insert(padded.end(), prev_tail_24k.begin(), prev_tail_24k.end());
                padded.insert(padded.end(), chunk_24k.begin(), chunk_24k.end());
                llama_voice::SpeechRestoreOptions ropts;
                ropts.lr_cutoff_hz = tts_restorer_cutoff_hz;
                ropts.soft_limit   = true;
                auto rr = restorer.restore(padded, 24000u, ropts);
                const size_t drop_48k = prev_tail_24k.size() * 2u;
                // Update left halo for next chunk from raw 24 kHz audio
                if (chunk_24k.size() >= kHalo24k) {
                    prev_tail_24k.assign(chunk_24k.end() - static_cast<std::ptrdiff_t>(kHalo24k), chunk_24k.end());
                } else {
                    prev_tail_24k.insert(prev_tail_24k.end(), chunk_24k.begin(), chunk_24k.end());
                    if (prev_tail_24k.size() > kHalo24k) {
                        prev_tail_24k.erase(prev_tail_24k.begin(),
                                            prev_tail_24k.begin() + static_cast<std::ptrdiff_t>(prev_tail_24k.size() - kHalo24k));
                    }
                }
                if (rr.audio_48k.size() > drop_48k) {
                    std::span<float> out_48k(rr.audio_48k.data() + drop_48k, rr.audio_48k.size() - drop_48k);
                    if (want_narrator_master) {
                        narrator_fx.process_inplace(out_48k);
                    }
                    if (do_stream_48k) {
                        return on_chunk(out_48k, is_final);
                    }
                    // Caller streams 24 kHz (e.g. live Wyoming :10207): halo-guarded 48->24 kHz sinc downsample
                    // preserves LavaSR v2 restoration + broadcast narrator EQ with zero chunk seams.
                    std::vector<float> ds_in;
                    ds_in.reserve(prev_fx_tail_48k.size() + out_48k.size());
                    ds_in.insert(ds_in.end(), prev_fx_tail_48k.begin(), prev_fx_tail_48k.end());
                    ds_in.insert(ds_in.end(), out_48k.begin(), out_48k.end());
                    const size_t drop_24k = prev_fx_tail_48k.size() / 2u;
                    const size_t keep_48 = std::min(kDownHalo48, out_48k.size()) & ~static_cast<size_t>(1);
                    prev_fx_tail_48k.assign(out_48k.end() - static_cast<std::ptrdiff_t>(keep_48), out_48k.end());
                    auto ds_24k = llama_voice::dsp::resample_sinc(ds_in, 48000u, 24000u);
                    if (ds_24k.size() > drop_24k) {
                        std::span<const float> out_24k(ds_24k.data() + drop_24k, ds_24k.size() - drop_24k);
                        return on_chunk(out_24k, is_final);
                    }
                    return on_chunk(ds_24k, is_final);
                }
                std::vector<float> tmp(chunk_24k.begin(), chunk_24k.end());
                if (do_stream_48k) {
                    auto up = llama_voice::dsp::resample_sinc(tmp, 24000u, 48000u);
                    if (want_narrator_master) narrator_fx.process_inplace(up);
                    return on_chunk(up, is_final);
                }
                if (want_narrator_master) narrator_fx.process_inplace(tmp);
                return on_chunk(tmp, is_final);
            };
        }

        llama_voice::BreezeTtsResult res;
        if (beats.size() == 1) {
            std::string clean;
            const auto eff = prepare_breeze_options_locked(text, opts, clean);
            if (clean.empty()) return {};
            res = breeze_tts.synthesize_stream(clean, eff, eff_cb, first_chunk_frames, chunk_frames, left_halo_frames);
        } else {
            const auto t_all0 = std::chrono::steady_clock::now();
            const uint32_t base_seed = (opts.seed == 0)
                ? static_cast<uint32_t>(resolve_sampler_seed(0))
                : opts.seed;
            for (size_t bi = 0; bi < beats.size(); ++bi) {
                if (bi > 0 && beats[bi].pause_before_ms > 0 && on_chunk) {
                    const uint32_t out_sr = do_stream_48k ? 48000u : 24000u;
                    const size_t n_pad = static_cast<size_t>(
                        (static_cast<double>(beats[bi].pause_before_ms) * 0.001) * static_cast<double>(out_sr));
                    if (n_pad > 0) {
                        std::vector<float> zbuf(n_pad, 0.0f);
                        prev_tail_24k.clear();
                        prev_fx_tail_48k.clear();
                        if (!on_chunk(zbuf, false)) break;
                    }
                }
                llama_voice::BreezeTtsSynthOptions b_in = opts;
                b_in.instruct = beats[bi].instruct;
                b_in.seed     = base_seed + static_cast<uint32_t>(bi);
                std::string b_clean;
                const auto eff = prepare_breeze_options_locked(beats[bi].text, b_in, b_clean);
                if (b_clean.empty()) continue;
                const int b_first_cf = (bi == 0) ? first_chunk_frames : 6;
                auto sub = breeze_tts.synthesize_stream(b_clean, eff, eff_cb, b_first_cf, chunk_frames, left_halo_frames);
                res.sample_rate   = do_stream_48k ? 48000u : sub.sample_rate;
                res.mode          = sub.mode;
                res.cfg_branches  = std::max(res.cfg_branches, sub.cfg_branches);
                res.n_frames     += sub.n_frames;
                res.text_enc_ms  += sub.text_enc_ms;
                res.ref_enc_ms   += sub.ref_enc_ms;
                res.backbone_ms  += sub.backbone_ms;
                res.depth_ms     += sub.depth_ms;
                res.decode_ms    += sub.decode_ms;
                if (bi == 0) res.ttfa_ms = sub.ttfa_ms;
            }
            res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        }
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        breeze_tts_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    llama_voice::Qwen3TtsSynthOptions prepare_qwen3_options(
        const std::string & text,
        const llama_voice::Qwen3TtsSynthOptions & opts,
        std::string & out_clean) const {
        auto parsed = llama_voice::VoiceDirectives::parse_segments(text, "", "", opts.language, opts.instruct);
        out_clean = llama_voice::VoiceDirectives::strip_directives(text);
        llama_voice::Qwen3TtsSynthOptions eff = opts;
        {
            std::string sl = eff.speaker;
            for (char & c : sl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (sl.rfind("qwen:", 0) == 0) eff.speaker = sl.substr(5);
            else if (sl.rfind("qwen3:", 0) == 0) eff.speaker = sl.substr(6);
            else eff.speaker = sl;
            if (eff.speaker.empty() || !has_qwen3_speaker_cached(eff.speaker)) eff.speaker = "ryan";
        }
        if ((eff.language.empty() || eff.language == "auto") && !parsed.final_language.empty()) {
            eff.language = parsed.final_language;
        }
        if (eff.instruct.empty() && !parsed.final_instruct.empty()) {
            eff.instruct = parsed.final_instruct;
        } else if (eff.instruct.empty() && !parsed.final_mood.empty()) {
            eff.instruct = llama_voice::BreezeActorRouter::mood_to_breeze_instruct(parsed.final_mood);
        }
        return eff;
    }

    llama_voice::Qwen3TtsResult synthesize_qwen3_tts_locked(
        const std::string & text,
        const llama_voice::Qwen3TtsSynthOptions & opts) {
        std::string clean;
        const auto eff = prepare_qwen3_options(text, opts, clean);
        if (clean.empty()) return {};
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_qwen3_tts_loaded_locked(&err)) {
            throw std::runtime_error("Failed to load Qwen3-TTS-12Hz: " + err);
        }
        refresh_pronunciations_locked(false);
        auto res = qwen3_tts.synthesize(clean, eff);
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        qwen3_tts_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    llama_voice::Qwen3TtsResult synthesize_qwen3_tts_stream_locked(
        const std::string &                        text,
        const llama_voice::Qwen3TtsSynthOptions &  opts,
        const llama_voice::Qwen3TtsModel::StreamCallback & on_chunk,
        int first_chunk_frames = 12,
        int chunk_frames       = 10,
        int left_halo_frames   = 25) {
        std::string clean;
        const auto eff = prepare_qwen3_options(text, opts, clean);
        if (clean.empty()) return {};
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_qwen3_tts_loaded_locked(&err)) {
            throw std::runtime_error("Failed to load Qwen3-TTS-12Hz: " + err);
        }
        refresh_pronunciations_locked(false);
        auto res = qwen3_tts.synthesize_stream(clean, eff, on_chunk, first_chunk_frames, chunk_frames, left_halo_frames);
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        qwen3_tts_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    llama_voice::Qwen3TtsResult synthesize_qwen3_tts_text_stream_locked(
        llama_voice::Qwen3TtsTextFeed &                    feed,
        const llama_voice::Qwen3TtsSynthOptions &          opts,
        const llama_voice::Qwen3TtsModel::StreamCallback & on_chunk,
        int first_chunk_frames = 8,
        int chunk_frames       = 10,
        int left_halo_frames   = 25) {
        llama_voice::Qwen3TtsSynthOptions eff = opts;
        eff.non_streaming_mode = false;
        if (eff.speaker.rfind("qwen3:", 0) == 0 || eff.speaker.rfind("qwen:", 0) == 0) {
            eff.speaker = eff.speaker.substr(eff.speaker.find(':') + 1);
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_qwen3_tts_loaded_locked(&err)) {
            throw std::runtime_error("Failed to load Qwen3-TTS-12Hz: " + err);
        }
        auto res = qwen3_tts.synthesize_text_stream(feed, eff, on_chunk, first_chunk_frames, chunk_frames, left_halo_frames);
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        qwen3_tts_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    llama_voice::KokoroSynthResult synthesize_kokoro_locked(
        const std::string & text,
        const llama_voice::KokoroSynthOptions & opts) {
        const std::string clean = llama_voice::VoiceDirectives::strip_directives(text);
        if (clean.empty()) return {};
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_kokoro_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload Kokoro-82M after idle sleep: " + err);
        }
        refresh_pronunciations_locked(false);
        auto res = kokoro.synthesize(clean, opts);
        maybe_shrink_gpu_scratch_locked();
        const int64_t tnow = now_ms();
        kokoro_last_used_ms.store(tnow);
        last_activity_ms.store(tnow);
        return res;
    }

    struct DetailedTranscribeReq {
        std::string language;
        bool        want_timestamps      = false;
        bool        want_word_timestamps = false;
        int         clean_mode_override  = -1; // -1 = server default, 0 = verbatim, 1 = clean
        int         beam_size_override   = 0;  // 0 = server default
        float       hotword_boost_ov     = -1.0f;
        bool        phonetic_snap        = true;
        std::string prompt_hotwords;
    };

    llama_voice::WhisperResult transcribe_detailed_locked(
        std::span<const float>              audio,
        uint32_t                            sample_rate,
        const std::string &                 lang_override,
        bool                                want_timestamps,
        const std::string &                 prompt_hotwords = {},
        const DetailedTranscribeReq *       ext_req         = nullptr,
        std::vector<llama_voice::CohereAsrWord> * out_words = nullptr) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_stt_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload STT after idle sleep: " + err);
        }
        const std::string & eff_lang = (ext_req && !ext_req->language.empty()) ? ext_req->language : lang_override;
        const std::string & eff_hw   = (ext_req && !ext_req->prompt_hotwords.empty()) ? ext_req->prompt_hotwords : prompt_hotwords;
        const int   eff_beam   = (ext_req && ext_req->beam_size_override > 0) ? ext_req->beam_size_override : stt_decode_opts.beam_size;
        const float eff_boost  = (ext_req && ext_req->hotword_boost_ov >= 0.0f) ? ext_req->hotword_boost_ov : stt_decode_opts.hotword_boost;
        const bool  eff_snap   = ext_req ? ext_req->phonetic_snap : true;

        std::vector<std::pair<std::string, float>> req_hw;
        bool restored_hw = false;
        if (!eff_hw.empty()) {
            parse_hotwords_text(eff_hw, req_hw);
            if (!req_hw.empty()) {
                apply_weighted_hotwords_locked(req_hw);
                restored_hw = true;
            }
        }

        if (stt_is_cohere) {
            const std::string req_lang = eff_lang.empty() ? stt_lang : eff_lang;
            if (should_use_lazy_whisper_for_lang(req_lang)) {
                std::string werr;
                if (ensure_lazy_whisper_loaded_locked(&werr)) {
                    llama_voice::WhisperTranscribeOptions wopts;
                    wopts.language      = canonical_stt_lang(req_lang);
                    wopts.translate     = stt_translate;
                    wopts.timestamps    = want_timestamps;
                    wopts.beam_size     = eff_beam;
                    wopts.hotword_boost = eff_boost;
                    wopts.phonetic_snap = eff_snap;
                    auto wr = lazy_whisper_stt.transcribe(audio, sample_rate, wopts);
                    if (restored_hw) refresh_hotwords_locked(true);
                    const int64_t tnow = now_ms();
                    lazy_whisper_last_used_ms.store(tnow);
                    last_activity_ms.store(tnow);
                    return wr;
                }
                std::fprintf(stderr, "[Server] Lazy Whisper fallback failed (%s), using Cohere\n", werr.c_str());
            }
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language        = req_lang;
            dopts.clean_mode      = (ext_req && ext_req->clean_mode_override >= 0) ? (ext_req->clean_mode_override != 0) : stt_clean_mode;
            dopts.word_timestamps = want_timestamps || stt_word_timestamps || (ext_req && ext_req->want_word_timestamps);
            dopts.beam_size       = eff_beam;
            dopts.hotword_boost   = eff_boost;
            dopts.phonetic_snap   = eff_snap;

            // If multi-turn timestamps/diarization are requested on a --stt-no-align server,
            // split the audio on quiet speech pauses and transcribe each turn cleanly!
            if (want_timestamps && !cohere_stt.config().has_align && sample_rate > 0) {
                const auto spans = llama_voice::split_audio_speech_turns(audio, sample_rate);
                if (spans.size() >= 2) {
                    llama_voice::WhisperResult wr;
                    wr.audio_s = static_cast<double>(audio.size()) / static_cast<double>(sample_rate);
                    double lp_wsum = 0.0, p_wsum = 0.0;
                    size_t tok_wsum = 0;
                    for (const auto & [s0, s1] : spans) {
                        auto sub = cohere_stt.transcribe(audio.subspan(s0, s1 - s0), sample_rate, dopts);
                        wr.mel_ms    += sub.mel_ms;
                        wr.encode_ms += sub.encode_ms;
                        wr.decode_ms += sub.decode_ms;
                        wr.total_ms  += sub.total_ms;
                        if (!sub.tokens.empty()) {
                            const size_t nt = sub.tokens.size();
                            lp_wsum  += static_cast<double>(sub.avg_logprob) * static_cast<double>(nt);
                            p_wsum   += static_cast<double>(sub.avg_prob) * static_cast<double>(nt);
                            tok_wsum += nt;
                        }
                        if (!sub.text.empty()) {
                            if (!wr.text.empty()) wr.text.push_back(' ');
                            wr.text += sub.text;
                            llama_voice::WhisperSegment seg;
                            seg.start_s = static_cast<double>(s0) / static_cast<double>(sample_rate);
                            seg.end_s   = static_cast<double>(s1) / static_cast<double>(sample_rate);
                            seg.text    = std::move(sub.text);
                            wr.segments.push_back(std::move(seg));
                        }
                    }
                    if (tok_wsum > 0) {
                        wr.avg_logprob = static_cast<float>(lp_wsum / static_cast<double>(tok_wsum));
                        wr.avg_prob    = static_cast<float>(p_wsum / static_cast<double>(tok_wsum));
                    }
                    if (restored_hw) refresh_hotwords_locked(true);
                    maybe_shrink_gpu_scratch_locked();
                    last_activity_ms.store(now_ms());
                    return wr;
                }
            }

            auto cr = cohere_stt.transcribe(audio, sample_rate, dopts);
            if (restored_hw) refresh_hotwords_locked(true);
            maybe_shrink_gpu_scratch_locked();
            last_activity_ms.store(now_ms());
            if (out_words) *out_words = cr.words;
            llama_voice::WhisperResult wr;
            wr.text      = std::move(cr.text);
            wr.tokens    = std::move(cr.tokens);
            wr.audio_s   = cr.audio_s;
            wr.mel_ms    = cr.mel_ms;
            wr.encode_ms = cr.encode_ms;
            wr.decode_ms   = cr.decode_ms;
            wr.total_ms    = cr.total_ms;
            wr.avg_logprob = cr.avg_logprob;
            wr.avg_prob    = cr.avg_prob;
            auto turns = llama_voice::group_cohere_words_into_turns(cr.words, wr.text, wr.audio_s);
            for (const auto & [s0, s1, txt] : turns) {
                llama_voice::WhisperSegment seg;
                seg.start_s = s0;
                seg.end_s   = s1;
                seg.text    = txt;
                wr.segments.push_back(std::move(seg));
            }
            return wr;
        }
        if (stt_is_whisper) {
            llama_voice::WhisperTranscribeOptions wopts;
            wopts.language      = eff_lang.empty() ? stt_lang : eff_lang;
            wopts.translate     = stt_translate;
            wopts.timestamps    = want_timestamps;
            wopts.beam_size     = eff_beam;
            wopts.hotword_boost = eff_boost;
            wopts.phonetic_snap = eff_snap;
            auto wr = whisper_stt.transcribe(audio, sample_rate, wopts);
            if (restored_hw) refresh_hotwords_locked(true);
            last_activity_ms.store(now_ms());
            return wr;
        }
        auto mr = stt.transcribe(audio, sample_rate);
        if (eff_snap && !mr.text.empty()) {
            if (!req_hw.empty()) mr.text = llama_voice::apply_phonetic_keyterm_snap(mr.text, req_hw);
            else if (!stt_base_hotwords.empty()) mr.text = llama_voice::apply_phonetic_keyterm_snap(mr.text, stt_base_hotwords);
        }
        if (restored_hw) refresh_hotwords_locked(true);
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        llama_voice::WhisperResult wr;
        wr.text      = std::move(mr.text);
        wr.tokens    = std::move(mr.tokens);
        wr.audio_s   = mr.audio_s;
        wr.encode_ms = mr.encode_ms;
        wr.decode_ms   = mr.decode_ms;
        wr.total_ms    = mr.total_ms;
        wr.avg_logprob = mr.avg_logprob;
        wr.avg_prob    = mr.avg_prob;
        if (!wr.text.empty()) {
            llama_voice::WhisperSegment seg;
            seg.start_s = 0.0;
            seg.end_s   = wr.audio_s;
            seg.text    = wr.text;
            wr.segments.push_back(std::move(seg));
        }
        return wr;
    }

    struct BatchAudioIn {
        std::span<const float> audio;
        uint32_t               sample_rate = 16000;
    };

    struct BatchAudioOut {
        std::string                             text;
        double                                  audio_s   = 0.0;
        double                                  mel_ms    = 0.0;
        double                                  encode_ms = 0.0;
        double                                  decode_ms = 0.0;
        double                                  align_ms  = 0.0;
        double                                  total_ms  = 0.0;
        std::vector<llama_voice::CohereAsrWord> words;
    };

    // Native batched STT (Cohere Transcribe 2.0 batched encoder+decoder; sequential fallback for Moonshine/Whisper).
    std::vector<BatchAudioOut> transcribe_batch_locked(
        const std::vector<BatchAudioIn> &                      inputs,
        const DetailedTranscribeReq &                          ext_req,
        int                                                    max_batch_size,
        std::function<void(size_t, const BatchAudioOut &)>     on_item_done = nullptr) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_stt_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload STT after idle sleep: " + err);
        }
        std::vector<BatchAudioOut> outs(inputs.size());
        if (inputs.empty()) return outs;

        const std::string & eff_lang = ext_req.language;
        const std::string & eff_hw   = ext_req.prompt_hotwords;
        const int   eff_beam   = (ext_req.beam_size_override > 0) ? ext_req.beam_size_override : stt_decode_opts.beam_size;
        const float eff_boost  = (ext_req.hotword_boost_ov >= 0.0f) ? ext_req.hotword_boost_ov : stt_decode_opts.hotword_boost;
        const bool  eff_snap   = ext_req.phonetic_snap;

        std::vector<std::pair<std::string, float>> req_hw;
        bool restored_hw = false;
        if (!eff_hw.empty()) {
            parse_hotwords_text(eff_hw, req_hw);
            if (!req_hw.empty()) {
                apply_weighted_hotwords_locked(req_hw);
                restored_hw = true;
            }
        }

        const std::string req_lang = eff_lang.empty() ? stt_lang : eff_lang;
        const bool use_cohere_batch = stt_is_cohere && !should_use_lazy_whisper_for_lang(req_lang);

        if (use_cohere_batch) {
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language        = req_lang;
            dopts.clean_mode      = (ext_req.clean_mode_override >= 0) ? (ext_req.clean_mode_override != 0) : stt_clean_mode;
            dopts.word_timestamps = ext_req.want_timestamps || stt_word_timestamps || ext_req.want_word_timestamps;
            dopts.beam_size       = eff_beam;
            dopts.hotword_boost   = eff_boost;
            dopts.phonetic_snap   = eff_snap;

            std::vector<llama_voice::CohereAsrBatchItem> items;
            items.reserve(inputs.size());
            for (const auto & in : inputs) {
                items.push_back({in.audio, in.sample_rate, dopts});
            }

            (void) cohere_stt.transcribe_batch(
                items,
                std::clamp(max_batch_size > 0 ? max_batch_size : 4, 1, 8),
                [&](size_t idx, const llama_voice::CohereAsrResult & cr) {
                    BatchAudioOut & bo = outs[idx];
                    bo.text      = cr.text;
                    bo.audio_s   = cr.audio_s;
                    bo.mel_ms    = cr.mel_ms;
                    bo.encode_ms = cr.encode_ms;
                    bo.decode_ms = cr.decode_ms;
                    bo.align_ms  = cr.align_ms;
                    bo.total_ms  = cr.total_ms;
                    bo.words     = cr.words;
                    if (on_item_done) on_item_done(idx, bo);
                });
            if (restored_hw) refresh_hotwords_locked(true);
            maybe_shrink_gpu_scratch_locked();
            last_activity_ms.store(now_ms());
            return outs;
        }

        // Sequential fallback for Moonshine, Whisper, or lazy-Whisper non-Cohere languages
        for (size_t i = 0; i < inputs.size(); ++i) {
            BatchAudioOut & bo = outs[i];
            if (inputs[i].audio.empty()) {
                if (on_item_done) on_item_done(i, bo);
                continue;
            }
            if (stt_is_cohere && should_use_lazy_whisper_for_lang(req_lang)) {
                std::string werr;
                if (ensure_lazy_whisper_loaded_locked(&werr)) {
                    llama_voice::WhisperTranscribeOptions wopts;
                    wopts.language      = canonical_stt_lang(req_lang);
                    wopts.translate     = stt_translate;
                    wopts.timestamps    = ext_req.want_timestamps;
                    wopts.beam_size     = eff_beam;
                    wopts.hotword_boost = eff_boost;
                    wopts.phonetic_snap = eff_snap;
                    auto wr = lazy_whisper_stt.transcribe(inputs[i].audio, inputs[i].sample_rate, wopts);
                    bo.text      = std::move(wr.text);
                    bo.audio_s   = wr.audio_s;
                    bo.mel_ms    = wr.mel_ms;
                    bo.encode_ms = wr.encode_ms;
                    bo.decode_ms = wr.decode_ms;
                    bo.total_ms  = wr.total_ms;
                    lazy_whisper_last_used_ms.store(now_ms());
                }
            } else if (stt_is_whisper) {
                llama_voice::WhisperTranscribeOptions wopts;
                wopts.language      = req_lang;
                wopts.translate     = stt_translate;
                wopts.timestamps    = ext_req.want_timestamps;
                wopts.beam_size     = eff_beam;
                wopts.hotword_boost = eff_boost;
                wopts.phonetic_snap = eff_snap;
                auto wr = whisper_stt.transcribe(inputs[i].audio, inputs[i].sample_rate, wopts);
                bo.text      = std::move(wr.text);
                bo.audio_s   = wr.audio_s;
                bo.mel_ms    = wr.mel_ms;
                bo.encode_ms = wr.encode_ms;
                bo.decode_ms = wr.decode_ms;
                bo.total_ms  = wr.total_ms;
            } else {
                auto mr = stt.transcribe(inputs[i].audio, inputs[i].sample_rate);
                if (eff_snap && !mr.text.empty()) {
                    if (!req_hw.empty()) mr.text = llama_voice::apply_phonetic_keyterm_snap(mr.text, req_hw);
                    else if (!stt_base_hotwords.empty()) mr.text = llama_voice::apply_phonetic_keyterm_snap(mr.text, stt_base_hotwords);
                }
                bo.text      = std::move(mr.text);
                bo.audio_s   = mr.audio_s;
                bo.encode_ms = mr.encode_ms;
                bo.decode_ms = mr.decode_ms;
                bo.total_ms  = mr.total_ms;
            }
            if (on_item_done) on_item_done(i, bo);
        }
        if (restored_hw) refresh_hotwords_locked(true);
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        return outs;
    }

    llama_voice::MoonshineResult transcribe_locked(
        std::span<const float> audio,
        uint32_t sample_rate,
        int max_tokens = 0,
        bool use_context = true,
        const std::string & lang_override = "",
        float trailing_pad_s = 0.0f) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_stt_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload STT after idle sleep: " + err);
        }
        if (stt_is_cohere) {
            // Wake verification passes use_context=false: keep wake checks locked to "en" when stt_lang=="auto"
            // so multilingual listening never perturbs English wake-word scoring.
            const std::string req_lang = !use_context
                ? ((stt_lang == "auto" || stt_lang.empty()) ? std::string("en") : stt_lang)
                : (!lang_override.empty() ? lang_override : stt_lang);
            if (use_context && should_use_lazy_whisper_for_lang(req_lang)) {
                std::string werr;
                if (ensure_lazy_whisper_loaded_locked(&werr)) {
                    llama_voice::WhisperTranscribeOptions wopts;
                    wopts.language      = canonical_stt_lang(req_lang);
                    wopts.translate     = stt_translate;
                    wopts.beam_size     = stt_decode_opts.beam_size;
                    wopts.hotword_boost = stt_decode_opts.hotword_boost;
                    auto wr = lazy_whisper_stt.transcribe(audio, sample_rate, wopts);
                    const int64_t tnow = now_ms();
                    lazy_whisper_last_used_ms.store(tnow);
                    last_activity_ms.store(tnow);
                    llama_voice::MoonshineResult res;
                    res.text      = std::move(wr.text);
                    res.tokens    = std::move(wr.tokens);
                    res.audio_s   = wr.audio_s;
                    res.encode_ms = wr.mel_ms + wr.encode_ms;
                    res.decode_ms = wr.decode_ms;
                    res.total_ms  = wr.total_ms;
                    return res;
                }
                std::fprintf(stderr, "[Server] Lazy Whisper fallback failed (%s), using Cohere\n", werr.c_str());
            }
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language       = req_lang;
            dopts.clean_mode     = stt_clean_mode;
            dopts.max_tokens     = max_tokens > 0 ? max_tokens : 256;
            dopts.beam_size      = stt_decode_opts.beam_size;
            dopts.hotword_boost  = stt_decode_opts.hotword_boost;
            dopts.trailing_pad_s = trailing_pad_s;
            auto cr = cohere_stt.transcribe(audio, sample_rate, dopts);
            maybe_shrink_gpu_scratch_locked();
            last_activity_ms.store(now_ms());
            llama_voice::MoonshineResult res;
            res.text        = std::move(cr.text);
            res.tokens      = std::move(cr.tokens);
            res.audio_s     = cr.audio_s;
            res.encode_ms   = cr.mel_ms + cr.encode_ms;
            res.decode_ms   = cr.decode_ms;
            res.total_ms    = cr.total_ms;
            res.avg_logprob = cr.avg_logprob;
            return res;
        }
        if (stt_is_whisper) {
            llama_voice::WhisperTranscribeOptions wopts;
            wopts.language      = stt_lang;
            wopts.translate     = stt_translate;
            wopts.beam_size     = stt_decode_opts.beam_size;
            wopts.hotword_boost = stt_decode_opts.hotword_boost;
            auto wr = whisper_stt.transcribe(audio, sample_rate, wopts);
            last_activity_ms.store(now_ms());
            llama_voice::MoonshineResult res;
            res.text      = std::move(wr.text);
            res.tokens    = std::move(wr.tokens);
            res.audio_s   = wr.audio_s;
            res.encode_ms = wr.mel_ms + wr.encode_ms;
            res.decode_ms = wr.decode_ms;
            res.total_ms  = wr.total_ms;
            return res;
        }
        auto res = stt.transcribe(audio, sample_rate, max_tokens, use_context);
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        return res;
    }

    // Atomic transcribe + cached GPU teacher-forced wake phrase LLR scoring under a single synth_mu lock
    // so k_cross / v_cross stay guaranteed coherent (~4-10 ms, 0 extra VRAM, 100% phrase- & speaker-agnostic!).
    llama_voice::MoonshineResult transcribe_and_score_wake_locked(
        std::span<const float>  audio,
        uint32_t                sample_rate,
        int                     max_tokens,
        const std::string &     model_name,
        bool                    want_llr,
        WakeLlrScore *          out_llr,
        std::string *           out_best_phrase,
        bool                    allow_short_suffix = true) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_stt_loaded_locked(&err)) {
            throw std::runtime_error(err.empty() ? "STT model unavailable" : err);
        }
        if (stt_is_whisper) {
            llama_voice::WhisperTranscribeOptions wopts;
            wopts.language  = stt_lang;
            wopts.translate = stt_translate;
            auto wres = whisper_stt.transcribe(audio, sample_rate, wopts);
            last_activity_ms.store(now_ms());
            llama_voice::MoonshineResult res;
            res.text      = std::move(wres.text);
            res.tokens    = std::move(wres.tokens);
            res.audio_s   = wres.audio_s;
            res.encode_ms = wres.mel_ms + wres.encode_ms;
            res.decode_ms = wres.decode_ms;
            res.total_ms  = wres.total_ms;
            return res;
        }
        llama_voice::MoonshineResult res;
        if (stt_is_cohere) {
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language      = stt_lang;
            dopts.clean_mode    = false;
            dopts.max_tokens    = max_tokens > 0 ? max_tokens : 48;
            dopts.beam_size     = 1;
            dopts.hotword_boost = 0.0f;
            dopts.phonetic_snap = false;
            auto cr = cohere_stt.transcribe(audio, sample_rate, dopts);
            res.text        = std::move(cr.text);
            res.tokens      = std::move(cr.tokens);
            res.audio_s     = cr.audio_s;
            res.encode_ms   = cr.mel_ms + cr.encode_ms;
            res.decode_ms   = cr.decode_ms;
            res.total_ms    = cr.total_ms;
            res.avg_logprob = cr.avg_logprob;
        } else {
            res = stt.transcribe(audio, sample_rate, max_tokens, /*use_context=*/false);
        }
        if (want_llr && out_llr != nullptr && !matches_wake_phrase_strict_or_custom(model_name, res.text, wake_custom_phrases)) {
            const auto candidates = build_wake_llr_phrases(model_name, wake_custom_phrases, allow_short_suffix);
            WakeLlrScore best;
            std::string best_ph;
            float best_joint = -200.0f;
            double total_llr_ms = 0.0;
            for (const auto & cand : candidates) {
                const auto toks = stt_is_cohere ? cohere_stt.encode_phrase(cand.phrase)
                                                : stt.encode_phrase(cand.phrase);
                if (toks.empty()) continue;
                llama_voice::MoonshinePhraseScore sc;
                if (stt_is_cohere) {
                    auto csc = cohere_stt.score_phrase_cached(toks);
                    sc.avg_logprob     = csc.avg_logprob;
                    sc.min_tok_logprob = csc.min_tok_logprob;
                    sc.avg_margin      = csc.avg_margin;
                    sc.min_tok_margin  = csc.min_tok_margin;
                    sc.ms              = csc.ms;
                    sc.tok_logprobs    = std::move(csc.tok_logprobs);
                    sc.tok_margins     = std::move(csc.tok_margins);
                } else {
                    sc = stt.score_phrase_cached(toks);
                }
                total_llr_ms += sc.ms;
                // Compute distinctive keyword-only LLR (excluding leading greeting like "Hey"/"," so
                // homophones such as "Hey Harvey" / "Hey Harris" cannot dilute keyword mismatch!)
                size_t key_off = 0;
                if (!cand.greeting_prefix.empty()) {
                    const auto ptoks = stt_is_cohere ? cohere_stt.encode_phrase(cand.greeting_prefix)
                                                     : stt.encode_phrase(cand.greeting_prefix);
                    if (!ptoks.empty() && ptoks.size() < toks.size() &&
                        std::equal(ptoks.begin(), ptoks.end(), toks.begin())) {
                        key_off = ptoks.size();
                    }
                }
                WakeLlrScore wsc;
                if (!sc.tok_logprobs.empty() && key_off < sc.tok_logprobs.size()) {
                    double k_lp_sum = 0.0, k_mg_sum = 0.0;
                    float  k_min    = 0.0f;
                    const size_t kn = sc.tok_logprobs.size() - key_off;
                    for (size_t i = key_off; i < sc.tok_logprobs.size(); ++i) {
                        const float lp = sc.tok_logprobs[i];
                        const float mg = (i < sc.tok_margins.size()) ? sc.tok_margins[i] : 0.0f;
                        k_lp_sum += lp;
                        k_mg_sum += mg;
                        if (i == key_off || lp < k_min) k_min = lp;
                    }
                    wsc.key_avg_logprob = static_cast<float>(k_lp_sum / static_cast<double>(kn));
                    wsc.key_min_logprob = k_min;
                    wsc.key_avg_margin  = static_cast<float>(k_mg_sum / static_cast<double>(kn));
                } else {
                    wsc.key_avg_logprob = sc.avg_logprob;
                    wsc.key_min_logprob = sc.min_tok_logprob;
                    wsc.key_avg_margin  = sc.avg_margin;
                }
                wsc.ps = std::move(sc);
                const float j = wake_llr_joint_score(wsc);
                if (j > best_joint) {
                    best_joint = j;
                    best       = std::move(wsc);
                    best_ph    = cand.phrase;
                }
            }
            best.ps.ms = total_llr_ms;
            *out_llr = std::move(best);
            if (out_best_phrase) *out_best_phrase = std::move(best_ph);
        }
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        return res;
    }

    // Wake-preroll forced-prefix continuation recovery (zero-reencode when Cohere encoder cache
    // matches `audio_16k`, ~10-25 ms CPU / ~4 ms GPU, 0 extra VRAM, 100% wake-phrase-agnostic).
    // Recovers far-field slurred wake+command utterances where unconstrained decoding misheard the
    // leading wake phrase and corrupted the opening command word (e.g. "Jarvis, turn on the kitchen."
    // -> "You are the stern of the kitchen." or "Jarvis, kitchen light on." -> "Driver's kitchen light on.").
    struct WakePrefixRecoveryResult {
        bool        recovered  = false;
        std::string prefix_used;
        std::string cmd_text;
        float       prefix_margin = -100.0f;
        float       cmd_logprob   = -100.0f;
        double      ms            = 0.0;
    };

    WakePrefixRecoveryResult try_wake_prefix_decode_locked(
        std::span<const float> audio_16k,
        const std::string &    model_name,
        const std::string &    lang_override = "") {
        WakePrefixRecoveryResult out;
        if (!stt_is_cohere || audio_16k.size() < 4800 || model_name.empty()) return out;
        const auto candidates = build_wake_llr_phrases(model_name, wake_custom_phrases, /*allow_short_suffix=*/true);
        if (candidates.empty()) return out;

        std::lock_guard<std::mutex> lk(synth_mu);
        if (!cohere_stt.is_loaded()) return out;
        const auto t0 = std::chrono::steady_clock::now();

        llama_voice::CohereAsrDecodeOptions dopts;
        dopts.language      = !lang_override.empty() ? lang_override : stt_lang;
        dopts.clean_mode    = stt_clean_mode;
        dopts.beam_size     = stt_decode_opts.beam_size;
        dopts.hotword_boost = stt_decode_opts.hotword_boost;
        dopts.max_tokens    = 64;
        dopts.phonetic_snap = true;

        // Re-encode once if needed so cached encoder K/V is guaranteed to match `audio_16k` cleanly
        // (and when called immediately after transcribe_locked on the same audio, check frame count first).
        auto score_best = [&]() -> std::pair<std::string, llama_voice::CohereAsrPhraseScore> {
            std::string best_ph;
            llama_voice::CohereAsrPhraseScore best_sc;
            float best_score = -200.0f;
            for (const auto & cand : candidates) {
                const auto toks = cohere_stt.encode_phrase(cand.phrase);
                if (toks.empty()) continue;
                auto sc = cohere_stt.score_phrase_cached(toks);
                if (sc.tok_logprobs.empty()) continue;
                const float metric = sc.avg_margin + 0.25f * sc.avg_logprob;
                if (metric > best_score) {
                    best_score = metric;
                    best_ph    = cand.phrase;
                    best_sc    = std::move(sc);
                }
            }
            return {best_ph, best_sc};
        };

        // Ensure encoder cache matches this exact clip (re-encode cleanly to avoid any stale/padded cache)
        {
            llama_voice::CohereAsrDecodeOptions enc_opts = dopts;
            enc_opts.beam_size     = 1;
            enc_opts.max_tokens    = 1; // populate encoder K/V cache only (~0.5 ms decode)
            enc_opts.hotword_boost = 0.0f;
            enc_opts.phonetic_snap = false;
            (void) cohere_stt.transcribe(audio_16k, 16000, enc_opts);
        }

        auto [best_ph, best_sc] = score_best();
        if (best_ph.empty() || best_sc.avg_margin < -5.5f) {
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return out;
        }

        auto clean_continuation = [](std::string s) -> std::string {
            size_t p = 0;
            while (p < s.size()) {
                const unsigned char c = static_cast<unsigned char>(s[p]);
                if (std::isspace(c) || c == ',' || c == ':' || c == ';' || c == '.' || c == '-' || c == '!') {
                    ++p;
                } else {
                    break;
                }
            }
            s = s.substr(p);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
            if (!s.empty() && std::islower(static_cast<unsigned char>(s.front()))) {
                s.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(s.front())));
            }
            return s;
        };

        auto count_words = [](const std::string & s) -> int {
            int n = 0;
            bool in_w = false;
            for (unsigned char c : s) {
                if (std::isalnum(c)) { if (!in_w) { ++n; in_w = true; } }
                else in_w = false;
            }
            return n;
        };

        // Evaluate both bare "<Wake>" and vocative "<Wake>," prefixes on the SAME cached encoder K/V
        // (zero re-encode!) so slurred "Jarvis, turn on..." never glues the trailing 's' onto "turn".
        const std::string tries[2] = { best_ph + ",", best_ph };
        std::string best_cmd;
        std::string best_pfx;
        float       best_lp = -100.0f;
        for (const std::string & pfx : tries) {
            const auto ptoks = cohere_stt.encode_phrase(pfx);
            if (ptoks.empty()) continue;
            auto cr = cohere_stt.decode_with_prefix_cached(ptoks, dopts);
            const std::string cmd = clean_continuation(cr.text);
            if (cmd.empty() || cr.tokens.empty()) continue;
            const int wc = count_words(cmd);
            if (wc < 1) continue;
            // Reject degenerate fragments (e.g. "'s turn..." where comma-less prefix split a word)
            if (cmd.front() == '\'') continue;
            if (best_cmd.empty() || cr.avg_logprob > best_lp + 0.02f) {
                best_cmd = cmd;
                best_pfx = pfx;
                best_lp  = cr.avg_logprob;
            }
        }

        out.ms            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.prefix_margin = best_sc.avg_margin;
        if (!best_cmd.empty() && best_lp >= -0.65f) {
            out.recovered   = true;
            out.prefix_used = std::move(best_pfx);
            out.cmd_text    = std::move(best_cmd);
            out.cmd_logprob = best_lp;
        }
        last_activity_ms.store(now_ms());
        return out;
    }

    bool stt_stream_acquire() {
        if (!stt_is_moonshine() && !stt_is_cohere) return false;
        bool expected = false;
        if (!stt_stream_busy.compare_exchange_strong(expected, true)) return false;
        if (stt_is_cohere) {
            // Fast path: when Cohere is already loaded, acquiring the audio buffer requires ZERO
            // GPU work so live barge-in STT on :10301 never stalls behind active TTS synthesis!
            if (!cohere_stt.is_loaded()) {
                std::lock_guard<std::mutex> lk(synth_mu);
                std::string err;
                if (!ensure_stt_loaded_locked(&err)) {
                    stt_stream_busy.store(false);
                    return false;
                }
            }
            std::lock_guard<std::mutex> clk(cohere_stream_mu);
            cohere_stream_pcm.clear();
            cohere_stream_pcm.reserve(16000 * 8);
            return true;
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_stt_loaded_locked(&err)) {
            stt_stream_busy.store(false);
            return false;
        }
        stt.stream_reset();
        return true;
    }

    void stt_stream_push_locked(std::span<const float> audio_16k) {
        if (stt_is_cohere) {
            std::lock_guard<std::mutex> clk(cohere_stream_mu);
            if (cohere_stream_pcm.size() + audio_16k.size() <= 16000u * 35u) {
                cohere_stream_pcm.insert(cohere_stream_pcm.end(), audio_16k.begin(), audio_16k.end());
            }
            return;
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        if (stt.is_loaded()) (void) stt.stream_push(audio_16k);
    }

    llama_voice::MoonshineResult stt_stream_peek_locked(int max_tokens = 32) {
        if (stt_is_cohere) {
            std::vector<float> snap;
            {
                std::lock_guard<std::mutex> clk(cohere_stream_mu);
                if (cohere_stream_pcm.size() < 320) return {};
                snap = cohere_stream_pcm;
            }
            std::lock_guard<std::mutex> lk(synth_mu);
            if (!cohere_stt.is_loaded()) return {};
            llama_voice::CohereAsrDecodeOptions dopts;
            dopts.language       = stt_lang;
            dopts.clean_mode     = stt_clean_mode;
            dopts.max_tokens     = max_tokens > 0 ? max_tokens : 64;
            dopts.beam_size      = stt_decode_opts.beam_size;
            dopts.hotword_boost  = stt_decode_opts.hotword_boost;
            dopts.trailing_pad_s = 0.32f; // prevents non-causal Conformer right-edge syllable corruption on partial peeks
            auto cr = cohere_stt.transcribe(snap, 16000, dopts);
            last_activity_ms.store(now_ms());
            llama_voice::MoonshineResult res;
            res.text        = std::move(cr.text);
            res.tokens      = std::move(cr.tokens);
            res.audio_s     = cr.audio_s;
            res.encode_ms   = cr.mel_ms + cr.encode_ms;
            res.decode_ms   = cr.decode_ms;
            res.total_ms    = cr.total_ms;
            res.enc_frames  = cr.enc_frames;
            res.avg_logprob = cr.avg_logprob;
            res.avg_prob    = cr.avg_prob;
            return res;
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        if (!stt.is_loaded()) return {};
        auto res = stt.stream_peek(max_tokens);
        last_activity_ms.store(now_ms());
        return res;
    }

    std::vector<llama_voice::CohereAsrStreamUpdate> cohere_stream_push_locked(
        llama_voice::CohereAsrStreamState & st,
        std::span<const float>              audio,
        uint32_t                            sample_rate) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!stt_is_cohere || !ensure_stt_loaded_locked(&err) || !cohere_stt.is_loaded()) return {};
        auto updates = cohere_stt.stream_push(st, audio, sample_rate);
        if (!updates.empty()) last_activity_ms.store(now_ms());
        return updates;
    }

    llama_voice::MoonshineResult cohere_stream_finish_locked(llama_voice::CohereAsrStreamState & st) {
        std::lock_guard<std::mutex> lk(synth_mu);
        llama_voice::MoonshineResult res;
        std::string err;
        if (!stt_is_cohere || !ensure_stt_loaded_locked(&err) || !cohere_stt.is_loaded()) {
            st.reset();
            return res;
        }
        auto upd = cohere_stt.stream_finish(st);
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        res.text        = std::move(upd.text);
        res.audio_s     = upd.audio_time_s;
        res.encode_ms   = upd.encode_ms;
        res.decode_ms   = upd.decode_ms;
        res.total_ms    = upd.total_compute_ms;
        res.avg_logprob = upd.avg_logprob;
        res.avg_prob    = upd.avg_prob;
        return res;
    }

    void stt_warmup_streaming_locked() {
        std::lock_guard<std::mutex> lk(synth_mu);
        if (stt_is_moonshine() && stt.is_loaded()) {
            stt.warmup_streaming();
        }
    }

    llama_voice::MoonshineResult stt_stream_finish_locked(const std::string & lang_override = "") {
        if (stt_is_cohere) {
            std::vector<float> snap;
            {
                std::lock_guard<std::mutex> clk(cohere_stream_mu);
                snap.swap(cohere_stream_pcm);
            }
            std::lock_guard<std::mutex> lk(synth_mu);
            llama_voice::MoonshineResult res;
            if (cohere_stt.is_loaded() && snap.size() >= 320) {
                const std::string req_lang = !lang_override.empty() ? lang_override : stt_lang;
                if (should_use_lazy_whisper_for_lang(req_lang)) {
                    std::string werr;
                    if (ensure_lazy_whisper_loaded_locked(&werr)) {
                        llama_voice::WhisperTranscribeOptions wopts;
                        wopts.language      = canonical_stt_lang(req_lang);
                        wopts.translate     = stt_translate;
                        wopts.beam_size     = stt_decode_opts.beam_size;
                        wopts.hotword_boost = stt_decode_opts.hotword_boost;
                        auto wr = lazy_whisper_stt.transcribe(snap, 16000, wopts);
                        res.text      = std::move(wr.text);
                        res.tokens    = std::move(wr.tokens);
                        res.audio_s   = wr.audio_s;
                        res.encode_ms = wr.mel_ms + wr.encode_ms;
                        res.decode_ms = wr.decode_ms;
                        res.total_ms  = wr.total_ms;
                        stt_stream_busy.store(false);
                        const int64_t tnow = now_ms();
                        lazy_whisper_last_used_ms.store(tnow);
                        last_activity_ms.store(tnow);
                        return res;
                    }
                    std::fprintf(stderr, "[Server] Lazy Whisper stream fallback failed (%s), using Cohere\n", werr.c_str());
                }
                llama_voice::CohereAsrDecodeOptions dopts;
                dopts.language      = req_lang;
                dopts.clean_mode    = stt_clean_mode;
                dopts.beam_size     = stt_decode_opts.beam_size;
                dopts.hotword_boost = stt_decode_opts.hotword_boost;
                auto cr = cohere_stt.transcribe(snap, 16000, dopts);
                res.text        = std::move(cr.text);
                res.tokens      = std::move(cr.tokens);
                res.audio_s     = cr.audio_s;
                res.encode_ms   = cr.mel_ms + cr.encode_ms;
                res.decode_ms   = cr.decode_ms;
                res.total_ms    = cr.total_ms;
                res.enc_frames  = cr.enc_frames;
                res.avg_logprob = cr.avg_logprob;
                res.avg_prob    = cr.avg_prob;
            }
            maybe_shrink_gpu_scratch_locked();
            last_activity_ms.store(now_ms());
            stt_stream_busy.store(false);
            return res;
        }
        std::lock_guard<std::mutex> lk(synth_mu);
        auto res = stt.stream_finish();
        maybe_shrink_gpu_scratch_locked();
        last_activity_ms.store(now_ms());
        stt_stream_busy.store(false);
        return res;
    }

    void stt_stream_release() {
        {
            std::lock_guard<std::mutex> clk(cohere_stream_mu);
            cohere_stream_pcm.clear();
        }
        stt_stream_busy.store(false);
    }

    bool iso_stream_acquire() {
        bool expected = false;
        if (!iso_stream_busy.compare_exchange_strong(expected, true)) return false;
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_isolator_loaded_locked(&err)) {
            iso_stream_busy.store(false);
            return false;
        }
        if (isolator_is_dpdfnet) {
            if (!dpdfnet_stream_state) dpdfnet_stream_state = dpdfnet.make_state();
            dpdfnet.stream_reset(*dpdfnet_stream_state, 16000);
        } else {
            voice_isolator.stream_reset();
        }
        return true;
    }

    void iso_stream_push_locked(std::span<const int16_t> pcm16_16k) {
        std::lock_guard<std::mutex> lk(synth_mu);
        if (isolator_is_dpdfnet) {
            if (dpdfnet.is_loaded() && dpdfnet_stream_state) {
                dpdfnet.stream_push_pcm16(pcm16_16k, *dpdfnet_stream_state);
                last_activity_ms.store(now_ms());
            }
        } else if (voice_isolator.is_loaded()) {
            voice_isolator.stream_push_pcm16(pcm16_16k);
            last_activity_ms.store(now_ms());
        }
    }

    std::vector<int16_t> iso_stream_finish_locked(llama_voice::VoiceIsolatorStats * stats = nullptr) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::vector<int16_t> out;
        if (isolator_is_dpdfnet) {
            if (dpdfnet.is_loaded() && dpdfnet_stream_state) {
                llama_voice::DpdfNetStats dp_st{};
                out = dpdfnet.stream_finish_pcm16(*dpdfnet_stream_state, audio_filter_blend, &dp_st);
                if (stats) {
                    stats->audio_s     = dp_st.audio_s;
                    stats->backbone_ms = dp_st.infer_ms;
                    stats->total_ms    = dp_st.total_ms;
                }
                last_activity_ms.store(now_ms());
            }
        } else if (voice_isolator.is_loaded()) {
            out = voice_isolator.stream_finish_pcm16(audio_filter_blend, stats);
            last_activity_ms.store(now_ms());
        }
        iso_stream_busy.store(false);
        return out;
    }

    void iso_stream_release() {
        iso_stream_busy.store(false);
    }

    llama_voice::OmniEncodeResult encode_omni_locked(std::span<const float> audio, uint32_t sample_rate) {
        std::lock_guard<std::mutex> lk(synth_mu);
        std::string err;
        if (!ensure_omni_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload Omni encoder after idle sleep: " + err);
        }
        auto res = omni.encode(audio, sample_rate);
        last_activity_ms.store(now_ms());
        return res;
    }

    llama_voice::SpeakerEmbedResult embed_speaker_locked(
        std::span<const float> audio,
        uint32_t               sample_rate,
        const std::string &    enroll_name,
        llama_voice::SpeakerMatch & out_match) {
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload Speaker ID after idle sleep: " + err);
        }
        auto res = speaker_id.embed(audio, sample_rate);
        if (!enroll_name.empty()) {
            speaker_id.enroll(enroll_name, res.embedding);
            if (!speaker_dir.empty()) (void) speaker_id.save_gallery_dir(speaker_dir);
            sync_speaker_cards_cache_unlocked();
            out_match = {enroll_name, 1.0f, 1.0f, {}, -1.0f};
        } else if (speaker_id.gallery_size() > 0) {
            out_match = speaker_id.identify(res.embedding, 0.38f, 0.06f);
        } else {
            out_match = {"unknown", 0.0f, 0.0f, {}, -1.0f};
        }
        last_activity_ms.store(now_ms());
        return res;
    }

    // Guided multi-sample biometric voice enrollment step (VAD quality gate + outlier rejection + persistence).
    bool enroll_speaker_step_locked(
        const std::string &                 name,
        std::span<const float>              audio,
        uint32_t                            sample_rate,
        bool                                reset_existing,
        llama_voice::SpeakerSampleQuality & out_q,
        float &                             out_consistency,
        size_t &                            out_samples,
        double &                            out_infer_ms,
        std::string &                       out_reason) {
        out_consistency = 0.0f;
        out_samples     = 0;
        out_infer_ms    = 0.0;
        out_q = llama_voice::SpeakerIdModel::prepare_speech_clip(
            audio, sample_rate, has_vad() ? &vad : nullptr, vad_threshold, 0.80);
        if (!out_q.accepted) {
            out_reason = out_q.tip;
            return false;
        }
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) {
            out_reason = "Failed to load Speaker ID: " + err;
            return false;
        }
        auto er = speaker_id.embed(out_q.active_16k, 16000);
        out_infer_ms = er.total_ms;
        last_activity_ms.store(now_ms());
        const bool ok = speaker_id.enroll_sample(name, er.embedding, &out_consistency, 0.45f, reset_existing);
        for (const auto & p : speaker_id.profiles()) {
            if (p.name == name) { out_samples = p.exemplars.size(); break; }
        }
        if (!ok) {
            out_reason = "Voice sample sounded different from earlier prompts (possible background voice or noise), please retry this prompt.";
            return false;
        }
        if (!speaker_dir.empty()) {
            (void) speaker_id.save_gallery_dir(speaker_dir);
        }
        sync_speaker_cards_cache_unlocked();
        out_reason = (out_samples >= 5)
            ? "Enrollment complete! Try the live verification test."
            : "Great capture! Move to the next prompt.";
        return true;
    }

    bool verify_speaker_locked(
        std::span<const float>              audio,
        uint32_t                            sample_rate,
        llama_voice::SpeakerSampleQuality & out_q,
        llama_voice::SpeakerMatch &         out_match,
        double &                            out_infer_ms,
        std::vector<float> *                out_emb = nullptr) {
        out_infer_ms = 0.0;
        out_match = {"unknown", 0.0f, 0.0f, {}, -1.0f};
        if (out_emb) out_emb->clear();
        out_q = llama_voice::SpeakerIdModel::prepare_speech_clip(
            audio, sample_rate, has_vad() ? &vad : nullptr, vad_threshold, 0.50);
        if (out_q.active_16k.empty()) return false;
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) return false;
        auto er = speaker_id.embed(out_q.active_16k, 16000);
        out_infer_ms = er.total_ms;
        last_activity_ms.store(now_ms());
        if (out_emb) *out_emb = er.embedding;
        if (speaker_id.gallery_size() > 0) {
            out_match = speaker_id.identify(er.embedding, 0.38f, 0.06f);
        }
        return out_match.name != "unknown";
    }

    bool identify_utterance_speaker_locked(
        std::span<const float>      audio,
        uint32_t                    sample_rate,
        llama_voice::SpeakerMatch & out_match,
        bool *                      out_blocked      = nullptr,
        std::vector<float> *        out_emb          = nullptr,
        double *                    out_speech_s     = nullptr,
        float *                     out_rms_dbfs     = nullptr,
        float *                     out_clipping_pct = nullptr) {
        out_match = {"unknown", 0.0f, 0.0f, {}, -1.0f};
        if (out_blocked) *out_blocked = false;
        if (out_emb) out_emb->clear();
        if (out_speech_s) *out_speech_s = 0.0;
        if (out_rms_dbfs) *out_rms_dbfs = -96.0f;
        if (out_clipping_pct) *out_clipping_pct = 0.0f;
        const bool can_embed = has_enrolled_speakers() ||
                               ((out_emb != nullptr || speaker_auto_guest) && (speaker_id.is_loaded() || !speaker_id_path.empty()));
        if (!can_embed || audio.empty()) return false;
        auto q = llama_voice::SpeakerIdModel::prepare_speech_clip(
            audio, sample_rate, has_vad() ? &vad : nullptr, vad_threshold, 0.45);
        if (out_speech_s) *out_speech_s = q.speech_s;
        if (out_rms_dbfs) *out_rms_dbfs = q.rms_dbfs;
        if (out_clipping_pct) *out_clipping_pct = q.clipping_pct;
        std::span<const float> clip = !q.active_16k.empty() ? std::span<const float>(q.active_16k) : audio;
        const uint32_t clip_sr      = !q.active_16k.empty() ? 16000u : sample_rate;
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) return false;
        auto er = speaker_id.embed(clip, clip_sr);
        last_activity_ms.store(now_ms());
        if (out_emb) *out_emb = er.embedding;
        if (speaker_id.profiles().empty()) return false;

        std::string best_owner, runner_owner, best_self;
        float best_owner_s = -1.0f, runner_owner_s = -1.0f, best_self_s = -1.0f;
        size_t owner_count = 0;
        for (const auto & p : speaker_id.profiles()) {
            const float c_sim = llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, p.centroid);
            float max_ex = c_sim;
            for (const auto & ex : p.exemplars) {
                max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, ex));
            }
            for (const auto & aex : p.adapted_exemplars) {
                max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, aex));
            }
            const float s = p.adapted_exemplars.empty()
                ? (0.65f * c_sim + 0.35f * max_ex)
                : (0.80f * c_sim + 0.20f * max_ex);
            if (is_blocked_speaker_name(p.name)) {
                if (s > best_self_s) { best_self_s = s; best_self = p.name; }
            } else {
                ++owner_count;
                if (s > best_owner_s) {
                    runner_owner   = best_owner;
                    runner_owner_s = best_owner_s;
                    best_owner     = p.name;
                    best_owner_s   = s;
                } else if (s > runner_owner_s) {
                    runner_owner   = p.name;
                    runner_owner_s = s;
                }
            }
        }
        if (!best_self.empty() && best_self_s >= wake_block_min_cos && best_self_s > best_owner_s + 0.08f) {
            if (out_blocked) *out_blocked = true;
            out_match.name  = best_self;
            out_match.score = best_self_s;
            return false;
        }
        out_match.score           = std::max(0.0f, best_owner_s);
        out_match.runner_up       = runner_owner;
        out_match.runner_up_score = runner_owner_s;
        out_match.margin          = (runner_owner_s > -0.5f) ? (best_owner_s - runner_owner_s) : 1.0f;
        if (!best_owner.empty() && best_owner_s >= 0.38f && (owner_count < 2 || out_match.margin >= 0.06f)) {
            out_match.name = best_owner;
            return true;
        }
        out_match.name = "unknown";
        return false;
    }

    // Score a 16 kHz audio window against the waking speaker's embedding and (when matched) their
    // enrolled gallery profile. Runs on CPU via speaker_id_mutex() when --aux-cpu is set (0 VRAM, 0 synth_mu lock).
    float score_audio_against_wake_speaker_locked(
        std::span<const float>     audio_16k,
        const std::vector<float> & wake_emb,
        const std::string &        wake_spk_name) {
        if (audio_16k.size() < 4800 || (wake_emb.empty() && wake_spk_name.empty())) return -1.0f;
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) return -1.0f;
        auto er = speaker_id.embed(audio_16k, 16000);
        if (er.embedding.empty()) return -1.0f;
        float best = wake_emb.empty()
            ? -1.0f
            : llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, wake_emb);
        if (!wake_spk_name.empty()) {
            for (const auto & p : speaker_id.profiles()) {
                if (p.name != wake_spk_name) continue;
                const float c_sim = llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, p.centroid);
                float max_ex = c_sim;
                for (const auto & ex : p.exemplars) {
                    max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, ex));
                }
                for (const auto & aex : p.adapted_exemplars) {
                    max_ex = std::max(max_ex, llama_voice::SpeakerIdModel::cosine_similarity(er.embedding, aex));
                }
                const float s = p.adapted_exemplars.empty()
                    ? (0.65f * c_sim + 0.35f * max_ex)
                    : (0.80f * c_sim + 0.20f * max_ex);
                if (s > best) best = s;
                break;
            }
        }
        return best;
    }

    bool remove_speaker_locked(const std::string & name) {
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        const bool removed = speaker_id.remove_speaker(name);
        if (removed) {
            sync_speaker_cards_cache_unlocked();
            if (!speaker_dir.empty()) {
                std::string safe;
                for (unsigned char c : name) {
                    if (std::isalnum(c) || c == '-' || c == '_') safe.push_back(static_cast<char>(std::tolower(c)));
                    else if (c == ' ') safe.push_back('_');
                }
                if (safe.empty()) safe = "speaker";
                std::error_code ec;
                std::filesystem::remove(std::filesystem::path(speaker_dir) / (safe + ".speaker"), ec);
            }
        }
        return removed;
    }

    bool set_speaker_card_locked(
        const std::string &                    name,
        const llama_voice::SpeakerPersonCard & card,
        std::string *                          err = nullptr) {
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(speaker_id_mutex());
            ok = speaker_id.set_person_card(name, card);
            if (ok) {
                if (!speaker_dir.empty()) {
                    (void) speaker_id.save_gallery_dir(speaker_dir, err);
                }
                sync_speaker_cards_cache_unlocked();
            }
        }
        if (ok) {
            std::lock_guard<std::mutex> wlk(last_wake_mu);
            flush_voice_context_file_locked();
        }
        return ok;
    }

    llama_voice::SpeakerAdaptResult adapt_speaker_embedding_locked(
        const std::string &        name,
        std::span<const float>     embedding,
        double                     speech_s,
        float                      rms_dbfs,
        float                      clipping_pct) {
        llama_voice::SpeakerAdaptOptions aopts;
        aopts.speech_s     = speech_s;
        aopts.rms_dbfs     = rms_dbfs;
        aopts.clipping_pct = clipping_pct;
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        auto res = speaker_id.adapt_sample(name, embedding, aopts);
        if (res.accepted) {
            if (!speaker_dir.empty()) (void) speaker_id.save_gallery_dir(speaker_dir);
            sync_speaker_cards_cache_unlocked();
        }
        return res;
    }

    llama_voice::SpeakerAdaptResult adapt_speaker_audio_locked(
        const std::string &                 name,
        std::span<const float>              audio,
        uint32_t                            sample_rate,
        llama_voice::SpeakerSampleQuality & out_q,
        double &                            out_infer_ms) {
        out_infer_ms = 0.0;
        out_q = llama_voice::SpeakerIdModel::prepare_speech_clip(
            audio, sample_rate, has_vad() ? &vad : nullptr, vad_threshold, 1.20);
        if (out_q.active_16k.empty()) {
            llama_voice::SpeakerAdaptResult r;
            r.reason = (out_q.rms_dbfs < -34.0f) ? "too_quiet" : "too_short";
            return r;
        }
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) {
            llama_voice::SpeakerAdaptResult r;
            r.reason = "speaker_id_unavailable";
            return r;
        }
        auto er = speaker_id.embed(out_q.active_16k, 16000);
        out_infer_ms = er.total_ms;
        last_activity_ms.store(now_ms());
        llama_voice::SpeakerAdaptOptions aopts;
        aopts.speech_s     = out_q.speech_s;
        aopts.rms_dbfs     = out_q.rms_dbfs;
        aopts.clipping_pct = out_q.clipping_pct;
        auto res = speaker_id.adapt_sample(name, er.embedding, aopts);
        if (res.accepted) {
            if (!speaker_dir.empty()) (void) speaker_id.save_gallery_dir(speaker_dir);
            sync_speaker_cards_cache_unlocked();
        }
        return res;
    }

    llama_voice::GuestObserveResult observe_guest_embedding_locked(
        std::span<const float> embedding,
        double                 speech_s,
        float                  rms_dbfs,
        float                  clipping_pct,
        const std::string &    room       = "",
        const std::string &    transcript = "") {
        llama_voice::GuestObserveOptions gopts;
        gopts.speech_s     = speech_s;
        gopts.rms_dbfs     = rms_dbfs;
        gopts.clipping_pct = clipping_pct;
        gopts.room         = room;
        gopts.transcript   = transcript;
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        auto res = speaker_id.observe_unmatched_speech(embedding, gopts);
        if (res.matched_or_created && !speaker_dir.empty()) {
            (void) speaker_id.save_gallery_dir(speaker_dir);
        }
        return res;
    }

    bool bind_guest_locked(
        const std::string &                    guest_id,
        const std::string &                    target_name,
        const llama_voice::SpeakerPersonCard * optional_card,
        bool                                   merge_if_exists,
        bool &                                 out_migrated_mem,
        std::string *                          err = nullptr) {
        out_migrated_mem = false;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(speaker_id_mutex());
            ok = speaker_id.bind_guest(guest_id, target_name, optional_card, merge_if_exists, err);
            if (ok) {
                if (!speaker_dir.empty()) (void) speaker_id.save_gallery_dir(speaker_dir, err);
                sync_speaker_cards_cache_unlocked();
            }
        }
        if (ok) {
            out_migrated_mem = speaker_memory.migrate_speaker(guest_id, target_name);
            std::lock_guard<std::mutex> wlk(last_wake_mu);
            flush_voice_context_file_locked();
        }
        return ok;
    }

    bool remove_guest_locked(const std::string & guest_id) {
        bool removed = false;
        {
            std::lock_guard<std::mutex> lk(speaker_id_mutex());
            removed = speaker_id.remove_guest(guest_id);
            if (removed && !speaker_dir.empty()) {
                (void) speaker_id.save_gallery_dir(speaker_dir);
            }
        }
        if (removed) {
            (void) speaker_memory.clear_speaker(guest_id);
        }
        return removed;
    }

    std::vector<llama_voice::DiarizedSegment> diarize_locked(
        std::span<const float> audio,
        uint32_t               sample_rate,
        const std::vector<std::tuple<double, double, std::string>> & segments) {
        std::lock_guard<std::mutex> lk(speaker_id_mutex());
        std::string err;
        if (!ensure_speaker_id_loaded_locked(&err)) {
            throw std::runtime_error("Failed to reload Speaker ID after idle sleep: " + err);
        }
        auto out = speaker_id.diarize(audio, sample_rate, segments, 0.45f);
        last_activity_ms.store(now_ms());
        return out;
    }

    void maybe_sleep_if_idle() {
        // Per-engine lazy eviction (e.g. --lazy-kokoro): frees Kokoro RAM & VRAM after lazy_idle_s
        // even when --idle-sleep-s 0 keeps primary Jarvis engines (Reverb/Moonshine/WeSpeaker) hot!
        if (kokoro_lazy && lazy_idle_s > 0 && kokoro.is_loaded()) {
            const int64_t k_idle = now_ms() - kokoro_last_used_ms.load();
            if (k_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (kokoro.is_loaded() &&
                    (now_ms() - kokoro_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    kokoro.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Kokoro-82M idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (omnivoice_lazy && lazy_idle_s > 0 && omnivoice.is_loaded()) {
            const int64_t o_idle = now_ms() - omnivoice_last_used_ms.load();
            if (o_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (omnivoice.is_loaded() &&
                    (now_ms() - omnivoice_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    omnivoice.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine OmniVoice idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (reverb_lazy && lazy_idle_s > 0 && pipeline.is_model_loaded()) {
            const int64_t r_idle = now_ms() - reverb_last_used_ms.load();
            if (r_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (pipeline.is_model_loaded() &&
                    (now_ms() - reverb_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    pipeline.unload_model_only();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Reverb-TTS idle for %ds -> unloaded (-311 MiB VRAM; shared HiggsDAC stays hot, rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (breeze_tts_lazy && lazy_idle_s > 0 && breeze_tts.is_loaded()) {
            const int64_t b_idle = now_ms() - breeze_tts_last_used_ms.load();
            if (b_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (breeze_tts.is_loaded() &&
                    (now_ms() - breeze_tts_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    breeze_tts.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Breeze-TTS-2 idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (ap_bwe_lazy && lazy_idle_s > 0 && ap_bwe.is_loaded()) {
            const int64_t a_idle = now_ms() - ap_bwe_last_used_ms.load();
            if (a_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (ap_bwe.is_loaded() &&
                    (now_ms() - ap_bwe_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    ap_bwe.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine AP-BWE idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (overtone_lazy && lazy_idle_s > 0 && overtone.is_loaded()) {
            const int64_t o_idle = now_ms() - overtone_last_used_ms.load();
            if (o_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (overtone.is_loaded() &&
                    (now_ms() - overtone_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    overtone.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Overtone idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (qwen3_tts_lazy && lazy_idle_s > 0 && qwen3_tts.is_loaded()) {
            const int64_t q_idle = now_ms() - qwen3_tts_last_used_ms.load();
            if (q_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (qwen3_tts.is_loaded() &&
                    (now_ms() - qwen3_tts_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    qwen3_tts.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Qwen3-TTS-12Hz idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (has_lazy_whisper() && lazy_idle_s > 0 && lazy_whisper_stt.is_loaded()) {
            const int64_t w_idle = now_ms() - lazy_whisper_last_used_ms.load();
            if (w_idle >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                std::lock_guard<std::mutex> lk(synth_mu);
                if (lazy_whisper_stt.is_loaded() &&
                    (now_ms() - lazy_whisper_last_used_ms.load()) >= static_cast<int64_t>(lazy_idle_s) * 1000LL) {
                    lazy_whisper_stt.unload();
                    llama_voice::platform::trim_heap();
                    std::fprintf(stderr, "[Server] Lazy engine Whisper STT idle for %ds -> unloaded (rss=%.1fMB)\n",
                                 lazy_idle_s, cur_rss_mb());
                }
            }
        }
        if (idle_sleep_s <= 0) return;
        if (stt_stream_busy.load() || iso_stream_busy.load()) return;
        const int64_t idle_ms = now_ms() - last_activity_ms.load();
        if (idle_ms < static_cast<int64_t>(idle_sleep_s) * 1000LL) return;
        std::lock_guard<std::mutex> lk(synth_mu);
        if (stt_stream_busy.load() || iso_stream_busy.load()) return;
        if (any_gpu_loaded() &&
            (now_ms() - last_activity_ms.load()) >= static_cast<int64_t>(idle_sleep_s) * 1000LL) {
            // Unload all GPU model borrowers BEFORE freeing the shared GPU backend
            // (CPU-pinned engines remain hot at 0 MiB VRAM!)
            if (use_gpu_for_speaker_id()) speaker_id.unload();
            voice_isolator.unload();
            omni.unload();
            if (use_gpu_for_stt()) {
                stt.unload();
                whisper_stt.unload();
                lazy_whisper_stt.unload();
                cohere_stt.unload();
            }
            if (use_gpu_for_tts()) {
                kokoro.unload();
                omnivoice.unload();
                pipeline.unload();
            }
            if (use_gpu_for_qwen3_tts()) {
                qwen3_tts.unload();
            }
            if (use_gpu_for_breeze_tts()) {
                breeze_tts.unload();
            }
            if (use_gpu_for_overtone()) {
                overtone.unload();
            }
            if (use_gpu_for_ap_bwe()) {
                ap_bwe.unload();
            }
            const bool aux_gpu_pinned =
                (use_gpu_for_restorer() && restorer.is_loaded()) ||
                (use_gpu_for_srota_turn() && srota_turn.is_loaded()) ||
                (use_gpu_for_diarizer() && diarizer.is_loaded());
            if (!aux_gpu_pinned) {
                if (gpu_allocr) {
                    llama_voice::free_shared_gpu_allocr(gpu_allocr);
                    gpu_allocr = nullptr;
                }
                if (gpu_backend) {
                    llama_voice::free_shared_gpu_backend(gpu_backend);
                    gpu_backend = nullptr;
                }
            } else {
                maybe_shrink_gpu_scratch_locked(0.0);
            }
            llama_voice::platform::trim_heap();
            std::fprintf(stderr, "[Server] Idle for %ds -> released GPU weights & backend (idle-sleep; rss=%.1fMB; CPU wake/kale/sidechat/vad/dpdfnet remain hot)\n",
                         idle_sleep_s, cur_rss_mb());
        }
    }
};

// Producer-consumer pipelined clause streaming: synthesizes clause i+1 on the GPU/CPU
// while the caller thread concurrently streams clause i over TCP/HTTP/WebSocket!
// Cancels synthesis immediately if the client disconnects mid-stream.
struct PipelinedClauseAudio {
    size_t               index = 0;
    std::vector<int16_t> pcm;
    double               synth_ms = 0.0;
    double               audio_s  = 0.0;
    std::string          log_line;
};

template <typename SynthFn, typename SendFn>
bool run_pipelined_clauses(
    const std::vector<std::string> & clauses,
    SynthFn &&                       synth_fn,
    SendFn &&                        send_fn,
    const std::atomic<bool> *        ext_cancel = nullptr) {
    auto is_cancelled = [&]() -> bool {
        return g_stop.load() || (ext_cancel && ext_cancel->load());
    };
    if (clauses.empty() || is_cancelled()) return !is_cancelled();
    if (clauses.size() == 1) {
        auto item = synth_fn(0, clauses[0]);
        if (is_cancelled()) return false;
        if (!item.log_line.empty()) std::fprintf(stderr, "%s\n", item.log_line.c_str());
        return send_fn(item);
    }

    std::mutex                        q_mu;
    std::condition_variable           q_cv;
    std::deque<PipelinedClauseAudio>  queue;
    bool                              prod_done = false;
    std::atomic<bool>                 cancelled{false};
    constexpr size_t                  kMaxQueue = 2;

    std::thread producer([&]() {
        for (size_t i = 0; i < clauses.size() && !cancelled.load() && !is_cancelled(); ++i) {
            PipelinedClauseAudio item;
            try {
                item = synth_fn(i, clauses[i]);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "[Pipeline] clause %zu synth error: %s\n", i, e.what());
                break;
            }
            if (!item.log_line.empty()) std::fprintf(stderr, "%s\n", item.log_line.c_str());
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&]() { return queue.size() < kMaxQueue || cancelled.load() || is_cancelled(); });
            if (cancelled.load() || is_cancelled()) break;
            queue.push_back(std::move(item));
            lk.unlock();
            q_cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(q_mu);
            prod_done = true;
        }
        q_cv.notify_all();
    });

    bool ok = true;
    while (true) {
        PipelinedClauseAudio item;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&]() { return !queue.empty() || prod_done || is_cancelled(); });
            if (is_cancelled()) {
                ok = false;
                cancelled.store(true);
                break;
            }
            if (queue.empty()) break;
            item = std::move(queue.front());
            queue.pop_front();
        }
        q_cv.notify_one();
        if (is_cancelled() || !send_fn(item)) {
            ok = false;
            cancelled.store(true);
            q_cv.notify_all();
            break;
        }
    }

    q_cv.notify_all();
    if (producer.joinable()) producer.join();
    return ok;
}

// ============================================================================
// Protocol A: OpenAI-compatible HTTP Server (/v1/audio/speech, /health, /v1/models)
// ============================================================================

void send_http_response(
    SocketHandle fd,
    int code,
    const char * status_text,
    const char * content_type,
    const void * body,
    size_t body_len,
    const std::string & extra_headers = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Connection: close\r\n"
        << extra_headers
        << "\r\n";
    const std::string h = hdr.str();
    send_all(fd, h.data(), h.size());
    if (body && body_len > 0) {
        send_all(fd, body, body_len);
    }
}

// Pure C++20 RFC 6455 OpenAI Realtime WebSocket session (/v1/realtime)
void handle_realtime_websocket(
    SocketHandle        fd,
    ServerState &       state,
    const std::string & ws_key,
    const std::string & query,
    const std::string & preread) {
    const std::string accept = llama_voice::ws::accept_key(ws_key);
    std::ostringstream hs;
    hs << "HTTP/1.1 101 Switching Protocols\r\n"
       << "Upgrade: websocket\r\n"
       << "Connection: Upgrade\r\n"
       << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
    const std::string hs_str = hs.str();
    if (!send_all(fd, hs_str.data(), hs_str.size())) {
        close_socket(fd);
        return;
    }

#ifdef _WIN32
    {
        DWORD ws_rcv_ms = 200;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&ws_rcv_ms), sizeof(ws_rcv_ms));
    }
#else
    {
        timeval ws_tv{0, 200000}; // 200 ms poll timeout for clean shutdown + room-quiet delegated task delivery
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &ws_tv, sizeof(ws_tv));
    }
#endif

    std::function<void()> on_ws_idle_tick;
    size_t preread_off = 0;
    auto recv_exact = [&](uint8_t * dst, size_t n) -> bool {
        size_t got = 0;
        if (preread_off < preread.size()) {
            const size_t take = std::min(n, preread.size() - preread_off);
            std::memcpy(dst, preread.data() + preread_off, take);
            preread_off += take;
            got += take;
        }
        while (got < n) {
            const auto r = ::recv(fd, reinterpret_cast<char *>(dst + got), static_cast<int>(n - got), 0);
            if (r < 0 && is_recv_retryable()) {
                if (g_stop.load()) return false;
                if (got == 0 && on_ws_idle_tick) on_ws_idle_tick();
                continue;
            }
            if (r <= 0) return false;
            got += static_cast<size_t>(r);
        }
        return true;
    };
    std::mutex ws_send_mu;
    auto send_fn = [&](const void * src, size_t n) -> bool {
        return send_all(fd, src, n);
    };
    auto send_fn_locked = [&](const void * src, size_t n) -> bool {
        std::lock_guard<std::mutex> lk(ws_send_mu);
        return send_all(fd, src, n);
    };

    static std::atomic<uint64_t> g_sess_seq{1};
    const uint64_t sid_num = g_sess_seq.fetch_add(1);
    const std::string session_id = "sess_" + std::to_string(sid_num);
    std::atomic<uint64_t> ev_seq{1};
    std::atomic<uint64_t> item_seq{1};
    std::atomic<uint64_t> resp_seq{1};

    std::string sess_voice = state.get_default_voice();
    std::string sess_model;
    std::string sess_lang;
    if (const size_t mp = query.find("model="); mp != std::string::npos) {
        size_t end = query.find('&', mp + 6);
        sess_model = query.substr(mp + 6, end == std::string::npos ? std::string::npos : (end - (mp + 6)));
    }
    int   input_sr    = 24000; // OpenAI Realtime PCM16 default (also supports 16000)
    float sess_speed  = 0.0f;  // 0 = engine default
    bool  sess_fx     = true;
    std::string sess_instructions = state.llm_cfg.system_prompt;
    std::string last_user_text;
    std::vector<float> input_pcm;
    bool stt_streaming = false;
    bool iso_streaming = false;
    bool sess_chatter_gate = false;
    std::unique_ptr<llama_voice::dsp::AcousticEchoCanceller> rt_aec;
    uint64_t rt_aec_cursor = llama_voice::dsp::PlaybackRefRing::kCursorAuto;
    if (state.aec_enabled) {
        rt_aec = std::make_unique<llama_voice::dsp::AcousticEchoCanceller>(state.aec_cfg);
    }
    llama_voice::DpdfNetModel::StatePtr rt_dpdf_state;
    if (state.iso_is_coupled_dpdfnet_16k()) {
        rt_dpdf_state = state.dpdfnet.make_state();
        state.dpdfnet.stream_reset(*rt_dpdf_state, 16000);
    }

    // Server-side VAD & full-duplex barge-in state (Silero VAD v5 neural GGUF if loaded, else RMS)
    bool   server_vad_enabled = false;
    float  vad_threshold      = 0.015f;
    float  vad_prob_threshold = state.has_vad() ? state.vad_threshold : 0.45f;
    double vad_silence_ms     = 600.0;
    double vad_eff_silence_ms = 600.0;
    double vad_min_speech_ms  = 200.0;
    bool   vad_auto_respond   = true;
    bool   vad_smart_eos      = true;
    bool   vad_smart_checked  = false;
    bool   vad_in_speech      = false;
    double vad_speech_ms      = 0.0;
    double vad_silence_acc_ms = 0.0;
    double vad_total_audio_ms = 0.0;
    llama_voice::SileroVadModel::State  neural_vad_state;
    llama_voice::TurnController         turn_ctrl;
    llama_voice::SrotaTurnStream        rt_srota_stream;
    llama_voice::StreamingSttStabilizer rt_stt_stab{3};
    llama_voice::CohereAsrStreamLatency rt_stream_latency        = state.cohere_stream_latency;
    llama_voice::CohereAsrStreamState   rt_cohere_stream;
    bool                                rt_cohere_stream_active  = false;
    size_t                              rt_cohere_fed_samples    = 0;
    llama_voice::ProsodyFeatures        rt_last_prosody;
    std::string                         rt_last_speaker;
    double                              rt_last_partial_ms       = 0.0;
    double                              rt_last_srota_ms         = 0.0;
    bool                                rt_spec_prefill_fired    = false;
    uint64_t                            rt_bridge_seq            = 0;
    std::vector<float>                  vad_pcm16k_buf;

    auto reset_rt_cohere_stream = [&]() {
        const std::string rt_lang = (state.stt_lang == "auto" && sess_lang == "en")
                                        ? std::string("auto")
                                        : (sess_lang.empty() ? state.stt_lang : sess_lang);
        llama_voice::CohereAsrStreamOptions sopts;
        sopts.language      = rt_lang;
        sopts.clean_mode    = state.stt_clean_mode;
        sopts.set_latency(rt_stream_latency);
        sopts.step_s        = 0.50f;
        sopts.pad_s         = 0.32f;
        sopts.wait_steps    = 1; // VAD already opened speech
        sopts.phonetic_snap = true;
        rt_cohere_stream.reset(sopts);
        rt_cohere_stream_active = false;
        rt_cohere_fed_samples   = 0;
    };

    auto use_rt_cohere_alignatt = [&]() -> bool {
        if (!state.stt_is_cohere || !state.cohere_alignatt || iso_streaming) return false;
        const std::string rt_lang = (state.stt_lang == "auto" && sess_lang == "en") ? std::string{} : sess_lang;
        return !state.should_use_lazy_whisper_for_lang(rt_lang.empty() ? state.stt_lang : rt_lang);
    };

    // Multi-turn chat history (for --llm-url Voice-to-Voice bridge)
    std::mutex chat_mu;
    std::vector<llama_voice::ChatMessage> chat_history;

    // Active background response thread (enables true full-duplex barge-in & heard-words truncation!)
    std::thread                        resp_thread;
    std::shared_ptr<std::atomic<bool>> active_cancel;
    std::atomic<bool>                  resp_active{false};
    std::string                        active_resp_id;
    std::string                        active_item_id;
    std::string                        active_user_turn_text;
    bool                               active_was_llm_turn = false;
    std::shared_ptr<llama_voice::BargeInTracker> active_barge_tracker;
    std::shared_ptr<llama_voice::BargeInTracker> last_barge_tracker;
    std::string                                  last_item_id;

    auto release_stt_stream = [&]() {
        if (stt_streaming) {
            state.stt_stream_release();
            stt_streaming = false;
        }
        if (iso_streaming) {
            state.iso_stream_release();
            iso_streaming = false;
        }
    };

    auto make_session_json = [&]() -> std::string {
        std::ostringstream js;
        js << "{\"id\":\"" << session_id << "\",\"object\":\"realtime.session\""
           << ",\"model\":\"" << json_escape(sess_model.empty() ? (state.has_reverb() ? "reverb-tts" : (state.has_kale() ? "kale-nano" : "moonshine-stt")) : sess_model) << "\""
           << ",\"modalities\":[\"text\",\"audio\"]"
           << ",\"voice\":\"" << json_escape(sess_voice) << "\""
           << ",\"input_audio_format\":\"pcm16\",\"output_audio_format\":\"pcm16\""
           << ",\"input_sample_rate\":" << input_sr << ",\"output_sample_rate\":24000"
           << ",\"turn_detection\":" << (server_vad_enabled
                ? ("{\"type\":\"server_vad\",\"engine\":\"" + std::string(state.has_vad() ? "silero-vad-v5" : "rms") +
                   "\",\"threshold\":" + std::to_string(state.has_vad() ? vad_prob_threshold : vad_threshold) +
                   ",\"silence_duration_ms\":" + std::to_string(static_cast<int>(vad_silence_ms)) +
                   ",\"smart_eos\":" + std::string(vad_smart_eos ? "true" : "false") +
                   ",\"turn_style\":\"" + std::string(llama_voice::turn_style_name(turn_ctrl.config().style)) + "\"" +
                   ",\"barge_in_min_ms\":" + std::to_string(static_cast<int>(std::lround(turn_ctrl.config().min_user_speech_frames * turn_ctrl.config().frame_ms))) +
                   ",\"barge_in_grace_ms\":" + std::to_string(static_cast<int>(std::lround(turn_ctrl.config().speech_grace_frames * turn_ctrl.config().frame_ms))) + "}")
                : std::string("null"))
           << ",\"capabilities\":{\"stt\":" << (state.has_stt() ? "true" : "false")
           << ",\"tts\":" << (state.has_tts() ? "true" : "false")
           << ",\"reverb\":" << (state.has_reverb() ? "true" : "false")
           << ",\"kale\":" << (state.has_kale() ? "true" : "false")
           << ",\"kokoro\":" << (state.has_kokoro() ? "true" : "false")
           << ",\"vad\":\"" << (state.has_vad() ? "silero-vad-v5" : "rms") << "\""
           << ",\"speaker_id\":" << (state.has_enrolled_speakers() ? "true" : "false")
           << ",\"llm_bridge\":" << (state.has_llm() ? "true" : "false")
           << ",\"aec\":" << (state.aec_enabled ? "true" : "false")
           << ",\"dpdfnet\":" << (rt_dpdf_state ? "true" : "false")
           << ",\"chatter_gate\":" << (sess_chatter_gate ? "true" : "false")
           << ",\"chatter_gate_available\":" << (state.chatter_gate ? "true" : "false")
           << ",\"barge_in\":true,\"barge_in_truncation\":true,\"async_delegation\":true,\"speaker_cards\":true,\"server_vad\":true}}";
        return js.str();
    };

    auto send_event = [&](const std::string & type, const std::string & extra_fields = "") -> bool {
        std::ostringstream js;
        js << "{\"event_id\":\"evt_" << sid_num << "_" << ev_seq.fetch_add(1) << "\",\"type\":\"" << type << "\"";
        if (!extra_fields.empty()) js << "," << extra_fields;
        js << "}";
        std::lock_guard<std::mutex> lk(ws_send_mu);
        return llama_voice::ws::write_text(send_fn, js.str());
    };

    auto join_or_cancel_response = [&](bool do_cancel, bool emit_cancelled_ev, double client_played_ms = -1.0) -> llama_voice::BargeInTruncation {
        llama_voice::BargeInTruncation trunc;
        if (do_cancel && active_cancel) {
            active_cancel->store(true);
        }
        if (resp_thread.joinable()) {
            resp_thread.join();
        }
        if (active_barge_tracker) {
            trunc = active_barge_tracker->compute_truncation(client_played_ms);
            last_barge_tracker = active_barge_tracker;
            last_item_id       = active_item_id;
        }
        if (do_cancel && active_was_llm_turn && !active_user_turn_text.empty()) {
            // Heard-words-only barge-in history commit: record ONLY what the user actually heard
            const std::string heard_entry = trunc.spoken_text.empty()
                ? std::string("[interrupted before speaking]")
                : trunc.spoken_text;
            {
                std::lock_guard<std::mutex> clk(chat_mu);
                chat_history.push_back({"user", active_user_turn_text});
                chat_history.push_back({"assistant", heard_entry});
                if (chat_history.size() > 20) chat_history.erase(chat_history.begin(), chat_history.begin() + 2);
            }
            if (!trunc.spoken_text.empty()) {
                state.record_agent_turn(trunc.spoken_text);
            }
        }
        if (do_cancel && emit_cancelled_ev && !active_resp_id.empty()) {
            std::ostringstream cf;
            cf << "\"response_id\":\"" << active_resp_id << "\""
               << ",\"item_id\":\"" << active_item_id << "\""
               << ",\"played_ms\":" << trunc.played_ms
               << ",\"total_audio_ms\":" << trunc.total_audio_ms
               << ",\"truncated\":" << (trunc.truncated ? "true" : "false")
               << ",\"spoken_text\":\"" << json_escape(trunc.spoken_text) << "\""
               << ",\"unspoken_text\":\"" << json_escape(trunc.unspoken_text) << "\"";
            (void) send_event("response.cancelled", cf.str());
        }
        active_resp_id.clear();
        active_item_id.clear();
        active_user_turn_text.clear();
        active_was_llm_turn = false;
        active_barge_tracker.reset();
        active_cancel.reset();
        resp_active.store(false);
        return trunc;
    };

    auto launch_response = [&](std::string explicit_text, std::string r_voice, std::string r_model, bool use_llm_bridge, std::string client_id = "", std::string r_lang = "") {
        (void) join_or_cancel_response(/*do_cancel=*/true, /*emit_cancelled_ev=*/false);
        const std::string resp_id = "resp_" + std::to_string(sid_num) + "_" + std::to_string(resp_seq.fetch_add(1));
        const std::string item_id = "item_" + std::to_string(sid_num) + "_" + std::to_string(item_seq.fetch_add(1));
        const std::string cid_json = client_id.empty() ? std::string{} : (",\"client_id\":\"" + json_escape(client_id) + "\"");
        auto cancel  = std::make_shared<std::atomic<bool>>(false);
        auto tracker = std::make_shared<llama_voice::BargeInTracker>();
        active_cancel         = cancel;
        active_resp_id        = resp_id;
        active_item_id        = item_id;
        active_user_turn_text = last_user_text;
        active_was_llm_turn   = (use_llm_bridge && state.has_llm());
        active_barge_tracker  = tracker;
        resp_active.store(true);
        turn_ctrl.on_response_started();

        const float speed_snap = sess_speed;
        const bool  fx_snap    = sess_fx;
        const std::string instr_snap = sess_instructions;
        const std::string user_snap  = last_user_text;
        const std::string lang_snap  = llama_voice::VoiceDirectives::normalize_tts_language(r_lang.empty() ? sess_lang : r_lang);

        resp_thread = std::thread([&, resp_id, item_id, cid_json, cancel, tracker, explicit_text, r_voice, r_model,
                                   use_llm_bridge, speed_snap, fx_snap, instr_snap, user_snap, lang_snap]() {
            auto finish_guard = [&]() { resp_active.store(false); };
            if (!send_event("response.created",
                            "\"response\":{\"id\":\"" + resp_id + "\",\"object\":\"realtime.response\",\"status\":\"in_progress\"" + cid_json + "}" + cid_json)) {
                finish_guard(); return;
            }
            if (!send_event("response.output_item.added",
                            "\"response_id\":\"" + resp_id + "\",\"output_index\":0,"
                            "\"item\":{\"id\":\"" + item_id + "\",\"object\":\"realtime.item\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\"}" + cid_json)) {
                finish_guard(); return;
            }

            const bool use_kokoro = state.use_kokoro_for(r_voice, r_model);
            const bool use_kale   = !use_kokoro && state.use_kale_for(r_voice, r_model);
            double total_ms = 0.0;
            double total_s  = 0.0;
            bool   ok       = true;
            llama_voice::AudioRunwayTracker audio_runway;

            auto stream_pcm_deltas = [&](const int16_t * pcm, size_t n_samp) -> bool {
                state.tap_playback_ref_pcm16({pcm, n_samp}, 24000);
                audio_runway.on_audio_emitted(static_cast<double>(n_samp) / 24000.0);
                constexpr size_t kChunkSamp = 2400; // 100 ms @ 24 kHz
                for (size_t off = 0; off < n_samp; off += kChunkSamp) {
                    if (cancel->load() || g_stop.load()) return false;
                    const size_t cnt = std::min(kChunkSamp, n_samp - off);
                    const std::string b64 = llama_voice::ws::base64_encode(
                        reinterpret_cast<const uint8_t *>(pcm + off), cnt * sizeof(int16_t));
                    std::ostringstream df;
                    df << "\"response_id\":\"" << resp_id << "\",\"item_id\":\"" << item_id
                       << "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" << b64 << "\"" << cid_json;
                    if (!send_event("response.audio.delta", df.str())) return false;
                }
                return true;
            };

            std::string rt_active_mood;
            std::string rt_active_expr;
            std::string rt_active_lang = (!lang_snap.empty() && lang_snap != "en") ? lang_snap : std::string{};
            const std::vector<int16_t> gap(2400, 0);
            auto can_direct_stream_clause = [&](const std::string & clause) -> int {
                if (state.use_breeze_tts_for(r_voice, r_model, clause, "", rt_active_lang)) return 1;
                if (state.use_qwen3_tts_for(r_voice, r_model, clause, "", rt_active_lang)) return 2;
                return 0;
            };
            auto stream_direct_clause = [&](size_t ci, const std::string & clause, int engine_id,
                                            bool & playback_started,
                                            std::chrono::steady_clock::time_point & playback_t0,
                                            double & emitted_ms) -> bool {
                bool first_pcm = true;
                double clause_audio_s = 0.0;
                const double clause_start_ms = emitted_ms + (ci > 0 ? (static_cast<double>(gap.size()) * 1000.0 / 24000.0) : 0.0);
                auto emit_chunk = [&](std::span<const float> chunk_f32, bool /*is_final*/) -> bool {
                    if (cancel->load() || g_stop.load()) return false;
                    if (chunk_f32.empty()) return true;
                    std::vector<int16_t> pcm;
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(chunk_f32, pcm);
                    if (first_pcm) {
                        first_pcm = false;
                        if (!playback_started) {
                            playback_started = true;
                            playback_t0 = std::chrono::steady_clock::now();
                            tracker->mark_playback_started();
                        }
                        if (ci > 0) {
                            if (!stream_pcm_deltas(gap.data(), gap.size())) return false;
                            emitted_ms += static_cast<double>(gap.size()) * 1000.0 / 24000.0;
                        }
                    }
                    const double chunk_s = static_cast<double>(pcm.size()) / 24000.0;
                    clause_audio_s += chunk_s;
                    emitted_ms += chunk_s * 1000.0;
                    return stream_pcm_deltas(pcm.data(), pcm.size());
                };
                if (engine_id == 1) {
                    llama_voice::BreezeTtsSynthOptions bopts;
                    bopts.speaker   = r_voice.empty() ? "S0" : r_voice;
                    bopts.studio_fx = false;
                    bopts.seed      = static_cast<uint32_t>(state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed));
                    const int breeze_first_cf = (emitted_ms > 0.0) ? 6 : -1;
                    auto bres = state.synthesize_breeze_tts_stream_locked(clause, bopts, emit_chunk, breeze_first_cf, 16);
                    total_ms += bres.total_ms;
                    total_s  += clause_audio_s;
                } else {
                    llama_voice::Qwen3TtsSynthOptions qopts;
                    qopts.speaker   = r_voice.empty() ? "ryan" : r_voice;
                    qopts.language  = rt_active_lang.empty() ? "auto" : rt_active_lang;
                    qopts.studio_fx = fx_snap;
                    const int qwen_first_cf = (emitted_ms > 0.0) ? 6 : 12;
                    auto qres = state.synthesize_qwen3_tts_stream_locked(clause, qopts, emit_chunk, qwen_first_cf, 10);
                    total_ms += qres.total_ms;
                    total_s  += clause_audio_s;
                }
                if (clause_audio_s > 0.0) {
                    tracker->record_clause(clause, clause_start_ms, clause_start_ms + clause_audio_s * 1000.0);
                }
                return !cancel->load() && !g_stop.load();
            };
            auto synth_one_clause = [&](size_t ci, const std::string & clause) -> PipelinedClauseAudio {
                PipelinedClauseAudio item;
                item.index = ci;
                if (state.use_breeze_tts_for(r_voice, r_model, clause, "", rt_active_lang)) {
                    llama_voice::BreezeTtsSynthOptions bopts;
                    bopts.speaker   = r_voice.empty() ? "S0" : r_voice;
                    bopts.studio_fx = false;
                    bopts.seed      = static_cast<uint32_t>(state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed));
                    auto bres = state.synthesize_breeze_tts_locked(clause, bopts);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(bres.audio, item.pcm);
                    item.synth_ms = bres.total_ms;
                    item.audio_s  = static_cast<double>(bres.audio.size()) / bres.sample_rate;
                } else if (state.use_qwen3_tts_for(r_voice, r_model, clause, "", rt_active_lang)) {
                    llama_voice::Qwen3TtsSynthOptions qopts;
                    qopts.speaker   = r_voice.empty() ? "ryan" : r_voice;
                    qopts.language  = rt_active_lang.empty() ? "auto" : rt_active_lang;
                    qopts.studio_fx = fx_snap;
                    auto qres = state.synthesize_qwen3_tts_locked(clause, qopts);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(qres.audio, item.pcm);
                    item.synth_ms = qres.total_ms;
                    item.audio_s  = static_cast<double>(qres.audio.size()) / qres.sample_rate;
                } else if (use_kokoro) {
                    llama_voice::KokoroSynthOptions kopts;
                    kopts.voice = r_voice.empty() ? "af_heart" : r_voice;
                    if (speed_snap > 0.0f) kopts.speed = speed_snap;
                    kopts.studio_fx = fx_snap;
                    auto kres = state.synthesize_kokoro_locked(clause, kopts);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
                    item.synth_ms = kres.total_ms;
                    item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
                } else if (use_kale) {
                    llama_voice::KaleSynthOptions kopts;
                    kopts.voice     = r_voice.empty() ? "kenzie" : r_voice;
                    kopts.speed     = (speed_snap > 0.0f) ? speed_snap : 1.16f;
                    kopts.studio_fx = fx_snap;
                    auto kres = state.synthesize_kale_locked(clause, kopts);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
                    item.synth_ms = kres.total_ms;
                    item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
                } else {
                    VoiceEntry entry;
                    if (!state.try_resolve_voice(r_voice, entry)) {
                        throw std::runtime_error("No Reverb-TTS voices loaded");
                    }
                    llama_voice::SynthesisOptions opts = entry.defaults;
                    if (speed_snap > 0.0f) opts.sampler.speed = speed_snap;
                    opts.studio_fx = fx_snap;
                    opts.language  = rt_active_lang;
                    auto rres = state.synthesize_locked(
                        clause, r_voice, &opts,
                        &rt_active_mood, &rt_active_mood,
                        &rt_active_expr, &rt_active_expr,
                        &rt_active_lang, &rt_active_lang);
                    item.pcm      = std::move(rres.audio_pcm16);
                    item.synth_ms = rres.total_ms;
                    item.audio_s  = static_cast<double>(rres.audio_f32.size()) / rres.sample_rate;
                }
                return item;
            };

            std::string full_transcript;

            if (use_llm_bridge && state.has_llm()) {
                // Full streaming Voice-to-Voice pipeline: LLM SSE -> live StreamChunker -> concurrent TTS -> WS audio deltas
                std::vector<llama_voice::ChatMessage> msgs;
                if (!instr_snap.empty()) {
                    msgs.push_back({"system", instr_snap});
                }
                {
                    std::lock_guard<std::mutex> clk(chat_mu);
                    for (const auto & m : chat_history) msgs.push_back(m);
                    msgs.push_back({"user", user_snap});
                }

                std::mutex cq_mu;
                std::condition_variable cq_cv;
                std::deque<std::string> clause_q;
                bool llm_done = false;
                size_t clause_idx = 0;

                // TTS consumer thread synthesizes clauses with audio-lead pacing ("Speak Early, Commit Late"):
                // Clause 0 starts at minimum TTFA; subsequent clauses pace to `realtime_lead_ms` (default 1200 ms)
                // ahead of real-time playback so barge-in cancels instantly with zero wasted future synthesis!
                std::thread tts_worker([&]() {
                    bool playback_started = false;
                    auto playback_t0      = std::chrono::steady_clock::now();
                    double emitted_ms     = 0.0;
                    while (true) {
                        std::string clause;
                        {
                            std::unique_lock<std::mutex> lk(cq_mu);
                            cq_cv.wait(lk, [&]() { return !clause_q.empty() || llm_done || cancel->load() || g_stop.load(); });
                            if (cancel->load() || g_stop.load()) break;
                            if (clause_q.empty()) break;
                            clause = std::move(clause_q.front());
                            clause_q.pop_front();
                        }
                        if (playback_started && state.realtime_lead_ms > 0) {
                            while (!cancel->load() && !g_stop.load()) {
                                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - playback_t0).count();
                                const double queued_ms = emitted_ms - elapsed_ms;
                                if (queued_ms <= static_cast<double>(state.realtime_lead_ms)) break;
                                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                            }
                            if (cancel->load() || g_stop.load()) break;
                        }
                        try {
                            const size_t cur_ci = clause_idx++;
                            const int direct_eng = can_direct_stream_clause(clause);
                            if (direct_eng > 0) {
                                if (!stream_direct_clause(cur_ci, clause, direct_eng, playback_started, playback_t0, emitted_ms)) {
                                    cancel->store(true);
                                    break;
                                }
                            } else {
                                auto item = synth_one_clause(cur_ci, clause);
                                if (cancel->load() || g_stop.load()) break;
                                total_ms += item.synth_ms;
                                total_s  += item.audio_s;
                                if (!playback_started) {
                                    playback_started = true;
                                    playback_t0 = std::chrono::steady_clock::now();
                                    tracker->mark_playback_started();
                                }
                                if (item.index > 0) {
                                    if (!stream_pcm_deltas(gap.data(), gap.size())) { cancel->store(true); break; }
                                    emitted_ms += static_cast<double>(gap.size()) * 1000.0 / 24000.0;
                                }
                                const double clause_start_ms = emitted_ms;
                                const double clause_end_ms   = clause_start_ms + item.audio_s * 1000.0;
                                tracker->record_clause(clause, clause_start_ms, clause_end_ms);
                                if (!stream_pcm_deltas(item.pcm.data(), item.pcm.size())) { cancel->store(true); break; }
                                emitted_ms = clause_end_ms;
                            }
                        } catch (const std::exception & e) {
                            std::fprintf(stderr, "[WS LLM->TTS] clause synth error: %s\n", e.what());
                            break;
                        }
                    }
                });

                std::string pending_text;
                bool first_clause = true;
                bool thought_bridge_fired = false;
                bool any_spoken_emitted   = false;
                bool server_confirmed_fast_turn = false;
                const auto llm_t0 = std::chrono::steady_clock::now();
                std::string llm_err;
                // Attach live zero-VRAM acoustic metadata (speaker + prosody + turn style) to upstream LLM request
                llama_voice::LlmStreamConfig req_llm_cfg = state.llm_cfg;
                if (!rt_last_speaker.empty()) {
                    req_llm_cfg.extra_headers.push_back({"X-Voice-Speaker", rt_last_speaker});
                    llama_voice::SpeakerPersonCard spk_card;
                    if (state.get_speaker_card_cached(rt_last_speaker, spk_card)) {
                        if (!spk_card.relationship.empty()) {
                            req_llm_cfg.extra_headers.push_back({"X-Voice-Speaker-Role", spk_card.relationship});
                        }
                        if (!spk_card.notes.empty()) {
                            std::string clean_notes = spk_card.notes;
                            for (char & c : clean_notes) if (c == '\r' || c == '\n') c = ' ';
                            req_llm_cfg.extra_headers.push_back({"X-Voice-Speaker-Notes", clean_notes});
                        }
                        req_llm_cfg.extra_headers.push_back({"X-Voice-Speaker-Info", spk_card.header_summary(rt_last_speaker)});
                    }
                    const std::string disp_nm = !spk_card.display_name.empty() ? spk_card.display_name : rt_last_speaker;
                    const std::string mem_hdr = state.speaker_memory.query_context(rt_last_speaker, disp_nm, user_snap, 4, 2, 420);
                    if (!mem_hdr.empty()) {
                        req_llm_cfg.extra_headers.push_back({"X-Voice-Speaker-Memory", mem_hdr});
                    }
                }
                if (rt_last_prosody.duration_s > 0.0f) {
                    req_llm_cfg.extra_headers.push_back({"X-Voice-Prosody", rt_last_prosody.header_value()});
                }
                req_llm_cfg.extra_headers.push_back({"X-Voice-Turn-Style", llama_voice::turn_style_name(turn_ctrl.config().style)});

                auto trigger_thinking_bridge = [&](bool is_tool_mode, const char * source_tag) {
                    if (!state.llm_bridge_ack || thought_bridge_fired || any_spoken_emitted) return;
                    thought_bridge_fired = true;
                    const std::string bridge = llama_voice::select_thinking_bridge_phrase(
                        user_snap, is_tool_mode, rt_bridge_seq++);
                    state.thinking_bridges_spoken.fetch_add(1, std::memory_order_relaxed);
                    (void) send_event("response.bridge.spoken",
                                      "\"response_id\":\"" + resp_id + "\",\"text\":\"" + json_escape(bridge) +
                                      "\",\"source\":\"" + source_tag + "\"");
                    {
                        std::lock_guard<std::mutex> lk(cq_mu);
                        clause_q.push_back(bridge);
                    }
                    cq_cv.notify_one();
                };

                const bool use_parallel_think =
                    (req_llm_cfg.reasoning_mode == "parallel") &&
                    llama_voice::voice_query_needs_reasoning(user_snap);

                static const bool qwen3_live_text_stream_en = []() {
                    const char * e = std::getenv("GGML_ARIFI_QWEN3_TEXT_STREAM");
                    return !(e && std::strcmp(e, "0") == 0);
                }();
                const bool use_qwen3_text_feed =
                    !use_parallel_think && qwen3_live_text_stream_en &&
                    state.use_qwen3_tts_for(r_voice, r_model, "", "", rt_active_lang);

                bool llm_ok = false;
                if (use_parallel_think) {
                    // Audio-runway-paced 2-slot "Think While Talking" with Verdict Guard:
                    //   Slot 0 (Anchor): generates Clause 1 immediately (EP_DEFER=1) with zero GPU contention,
                    //                    then paces subsequent clauses against live audio_runway while Slot 1 thinks.
                    //   Slot 1 (EP):     streams background <think>...</think> into ParallelThoughtState & WS thought lane.
                    llama_voice::ThinkWhileTalkingConfig twt_cfg;
                    auto ep_state = std::make_shared<llama_voice::ParallelThoughtState>();
                    auto ep_cancel = std::make_shared<std::atomic<bool>>(false);
                    std::thread ep_thread;
                    bool ep_started = false;

                    auto launch_ep = [&]() {
                        if (ep_started) return;
                        ep_started = true;
                        llama_voice::LlmStreamConfig ep_cfg = req_llm_cfg;
                        ep_cfg.reasoning_mode = "on";
                        ep_cfg.id_slot        = 1;
                        ep_cfg.max_tokens     = twt_cfg.thought_budget_tokens;
                        ep_thread = std::thread([ep_cfg, msgs, ep_state, ep_cancel, cancel, &send_event, resp_id, item_id]() {
                            std::string ep_spoken, ep_err;
                            (void) llama_voice::stream_openai_chat(
                                ep_cfg, msgs,
                                [&](const std::string & /*delta*/) -> bool {
                                    return !ep_cancel->load() && !cancel->load() && !g_stop.load();
                                },
                                *ep_cancel,
                                &ep_spoken,
                                &ep_err,
                                [&](const std::string & thought_delta) -> bool {
                                    if (ep_cancel->load() || cancel->load() || g_stop.load()) return false;
                                    ep_state->append_thought(thought_delta);
                                    (void) send_event("response.thought.delta",
                                                      "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                                      "\",\"delta\":\"" + json_escape(thought_delta) + "\"");
                                    return true;
                                });
                            if (!ep_spoken.empty()) ep_state->set_final_answer(ep_spoken);
                            ep_state->mark_done();
                        });
                    };

                    auto push_spoken_clause = [&](const std::string & txt) {
                        std::string cl = txt;
                        while (!cl.empty() && std::isspace(static_cast<unsigned char>(cl.front()))) cl.erase(cl.begin());
                        while (!cl.empty() && std::isspace(static_cast<unsigned char>(cl.back()))) cl.pop_back();
                        if (cl.empty()) return;
                        if (!full_transcript.empty()) full_transcript.push_back(' ');
                        full_transcript += cl;
                        any_spoken_emitted = true;
                        (void) send_event("response.audio_transcript.delta",
                                          "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                          "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" +
                                          json_escape((full_transcript.size() > cl.size() ? " " : "") + cl) + "\"");
                        {
                            std::lock_guard<std::mutex> lk(cq_mu);
                            clause_q.push_back(std::move(cl));
                        }
                        cq_cv.notify_one();
                    };

                    int fillers_used = 0;
                    bool verdict_waited = false;
                    llm_ok = true;
                    for (int ci = 0; ci < twt_cfg.max_anchor_clauses && !cancel->load() && !g_stop.load(); ++ci) {
                        if (ci > 0) {
                            while (!ep_state->is_done() && audio_runway.runway_s() > twt_cfg.lead_s &&
                                   !cancel->load() && !g_stop.load()) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                            }
                            if (cancel->load() || g_stop.load()) break;
                        }
                        const bool th_done = ep_state->is_done();
                        std::vector<llama_voice::ChatMessage> anchor_msgs;
                        anchor_msgs.push_back({"system", llama_voice::ThinkWhileTalking::build_anchor_steering_prompt(
                            instr_snap, ep_state->thought_snapshot(900), th_done, ep_state->final_answer(), full_transcript)});
                        for (const auto & m : msgs) {
                            if (m.role != "system") anchor_msgs.push_back(m);
                        }
                        llama_voice::LlmStreamConfig a_cfg = req_llm_cfg;
                        a_cfg.reasoning_mode = "off";
                        a_cfg.id_slot        = 0;
                        a_cfg.max_tokens     = th_done ? 128 : twt_cfg.anchor_clause_tokens;
                        if (!th_done) a_cfg.stop = {"\n"};

                        std::string cand;
                        std::string a_err;
                        const bool a_ok = llama_voice::stream_openai_chat(
                            a_cfg, anchor_msgs,
                            [&](const std::string & /*d*/) -> bool { return !cancel->load() && !g_stop.load(); },
                            *cancel, &cand, &a_err);
                        if (ci == 0) launch_ep(); // EP_DEFER=1: Anchor Clause 1 had GPU to itself; now EP starts!
                        if (!a_ok) {
                            if (full_transcript.empty()) { llm_ok = false; llm_err = a_err; }
                            break;
                        }
                        if (cand.empty()) {
                            if (!th_done) {
                                (void) ep_state->wait_done(twt_cfg.hold_max_s, *cancel);
                                continue;
                            }
                            break;
                        }
                        // Verdict Guard: intercept early numbers/yes-no/conclusions while EP is still thinking!
                        if (!th_done && llama_voice::ThinkWhileTalking::contains_early_verdict(cand)) {
                            (void) send_event("response.verdict.held",
                                              "\"response_id\":\"" + resp_id + "\",\"held_clause\":\"" +
                                              json_escape(cand) + "\"");
                            if (fillers_used < twt_cfg.max_fillers) {
                                push_spoken_clause(llama_voice::ThinkWhileTalking::select_verdict_hold_bridge(
                                    static_cast<size_t>(fillers_used++)));
                            }
                            if (!verdict_waited) {
                                verdict_waited = true;
                                (void) ep_state->wait_done(twt_cfg.hold_max_s, *cancel);
                            }
                            continue;
                        }
                        push_spoken_clause(cand);
                        if (th_done) break;
                    }
                    ep_cancel->store(true);
                    if (ep_thread.joinable()) ep_thread.join();
                } else if (use_qwen3_text_feed) {
                    // True bidirectional LLM token -> Qwen3TtsTextFeed -> causal 24 kHz PCM streaming!
                    // Stop the clause-based tts_worker cleanly and run a single live text-stream worker instead.
                    {
                        std::lock_guard<std::mutex> lk(cq_mu);
                        llm_done = true;
                    }
                    cq_cv.notify_all();
                    if (tts_worker.joinable()) tts_worker.join();

                    llama_voice::Qwen3TtsTextFeed q3_feed;
                    std::thread q3_worker([&]() {
                        bool playback_started = false;
                        double emitted_ms = 0.0;
                        llama_voice::Qwen3TtsSynthOptions qopts;
                        qopts.speaker   = r_voice.empty() ? "ryan" : r_voice;
                        qopts.language  = rt_active_lang.empty() ? "auto" : rt_active_lang;
                        qopts.studio_fx = fx_snap;
                        auto emit_chunk = [&](std::span<const float> chunk_f32, bool /*is_final*/) -> bool {
                            if (cancel->load() || g_stop.load()) { q3_feed.cancel(); return false; }
                            if (chunk_f32.empty()) return true;
                            std::vector<int16_t> pcm;
                            llama_voice::dsp::StudioFxChain::float_to_pcm16(chunk_f32, pcm);
                            if (!playback_started) {
                                playback_started = true;
                                tracker->mark_playback_started();
                            }
                            const double chunk_s = static_cast<double>(pcm.size()) / 24000.0;
                            total_s    += chunk_s;
                            emitted_ms += chunk_s * 1000.0;
                            return stream_pcm_deltas(pcm.data(), pcm.size());
                        };
                        try {
                            auto qres = state.synthesize_qwen3_tts_text_stream_locked(q3_feed, qopts, emit_chunk, 8, 10, 25);
                            total_ms += qres.total_ms;
                        } catch (const std::exception & e) {
                            std::fprintf(stderr, "[WS LLM->Qwen3TextStream] error: %s\n", e.what());
                        }
                    });

                    llm_ok = llama_voice::stream_openai_chat(
                        req_llm_cfg,
                        msgs,
                        [&](const std::string & delta) -> bool {
                            if (cancel->load() || g_stop.load()) { q3_feed.cancel(); return false; }
                            any_spoken_emitted = true;
                            (void) send_event("response.audio_transcript.delta",
                                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                              "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" + json_escape(delta) + "\"");
                            q3_feed.push_text(delta);
                            return true;
                        },
                        *cancel,
                        &full_transcript,
                        &llm_err,
                        [&](const std::string & thought_delta) -> bool {
                            if (cancel->load() || g_stop.load()) return false;
                            (void) send_event("response.thought.delta",
                                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                              "\",\"delta\":\"" + json_escape(thought_delta) + "\"");
                            return true;
                        });
                    if (cancel->load() || g_stop.load()) q3_feed.cancel();
                    else q3_feed.finish();
                    if (q3_worker.joinable()) q3_worker.join();
                    if (!full_transcript.empty()) {
                        tracker->record_clause(full_transcript, 0.0, total_s * 1000.0);
                    }
                } else {
                    llm_ok = llama_voice::stream_openai_chat(
                        req_llm_cfg,
                        msgs,
                        [&](const std::string & delta) -> bool {
                            if (cancel->load() || g_stop.load()) return false;
                            any_spoken_emitted = true;
                            (void) send_event("response.audio_transcript.delta",
                                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                              "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" + json_escape(delta) + "\"");
                            pending_text += delta;
                            llama_voice::StreamChunkerConfig llm_chunk_cfg;
                            llm_chunk_cfg.first_subclause_min_chars = 20;
                            std::string ready = llama_voice::StreamChunker::pop_ready_clause(pending_text, first_clause, llm_chunk_cfg);
                            if (!ready.empty()) {
                                first_clause = false;
                                {
                                    std::lock_guard<std::mutex> lk(cq_mu);
                                    clause_q.push_back(std::move(ready));
                                }
                                cq_cv.notify_one();
                            }
                            return true;
                        },
                        *cancel,
                        &full_transcript,
                        &llm_err,
                        [&](const std::string & thought_delta) -> bool {
                            if (cancel->load() || g_stop.load()) return false;
                            // Fallback timer trigger when upstream LLM does not emit SSE chunk-0 reasoning_auto
                            if (state.llm_bridge_ack && !thought_bridge_fired && !any_spoken_emitted && !server_confirmed_fast_turn) {
                                const double wait_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - llm_t0).count();
                                if (wait_ms >= 220.0) {
                                    trigger_thinking_bridge(false, "thought_timer");
                                }
                            }
                            (void) send_event("response.thought.delta",
                                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                              "\",\"delta\":\"" + json_escape(thought_delta) + "\"");
                            return true;
                        },
                        [&](const llama_voice::LlmReasoningAutoTelemetry & ra) -> bool {
                            if (cancel->load() || g_stop.load()) return false;
                            std::ostringstream raf;
                            raf << "\"response_id\":\"" << resp_id
                                << "\",\"engaged\":" << (ra.engaged ? "true" : "false")
                                << ",\"mode\":\"" << json_escape(ra.mode)
                                << "\",\"trig\":\"" << json_escape(ra.trig)
                                << "\",\"tok_idx\":" << ra.tok_idx
                                << ",\"lp\":" << ra.lp
                                << ",\"entropy\":" << ra.entropy;
                            (void) send_event("response.reasoning_auto", raf.str());
                            if (ra.engaged) {
                                // Sub-100 ms exact signal from ArifiLabs/llama.cpp >= 89e4b6354d: speak bridge immediately!
                                trigger_thinking_bridge(ra.mode == "tools", "reasoning_auto");
                            } else {
                                // Server confirmed fast non-thinking turn: stay silent until real tokens arrive
                                server_confirmed_fast_turn = true;
                            }
                            return true;
                        });
                }

                if (!full_transcript.empty()) {
                    tracker->set_full_text(full_transcript);
                }
                if (!cancel->load() && !pending_text.empty()) {
                    for (auto & tail : llama_voice::StreamChunker::split_for_synthesis(pending_text, {}, false)) {
                        std::lock_guard<std::mutex> lk(cq_mu);
                        clause_q.push_back(std::move(tail));
                    }
                    cq_cv.notify_one();
                }
                {
                    std::lock_guard<std::mutex> lk(cq_mu);
                    llm_done = true;
                }
                cq_cv.notify_all();
                if (tts_worker.joinable()) tts_worker.join();

                if (!llm_ok && !cancel->load()) {
                    (void) send_event("error", "\"error\":{\"type\":\"server_error\",\"message\":\"" + json_escape(llm_err) + "\"}");
                    ok = false;
                } else if (!cancel->load() && !full_transcript.empty()) {
                    std::lock_guard<std::mutex> clk(chat_mu);
                    chat_history.push_back({"user", user_snap});
                    chat_history.push_back({"assistant", full_transcript});
                    if (chat_history.size() > 20) chat_history.erase(chat_history.begin(), chat_history.begin() + 2);
                }
            } else {
                full_transcript = explicit_text;
                tracker->set_full_text(full_transcript);
                if (!send_event("response.audio_transcript.delta",
                                "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                                "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" + json_escape(full_transcript) + "\"")) {
                    finish_guard(); return;
                }
                const auto probe_rt = llama_voice::VoiceDirectives::parse_segments(full_transcript);
                const size_t rt_spoken_n = llama_voice::StreamChunker::spoken_char_count(full_transcript);
                const bool rt_low_ttfa = rt_spoken_n > (probe_rt.had_directives ? 160u : 115u);
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(full_transcript, {}, rt_low_ttfa);
                double emitted_ms = 0.0;
                bool any_direct = false;
                for (const auto & cl : clauses) {
                    if (can_direct_stream_clause(cl) > 0) { any_direct = true; break; }
                }
                if (any_direct) {
                    bool pb_started = false;
                    auto pb_t0      = std::chrono::steady_clock::now();
                    for (size_t ci = 0; ci < clauses.size(); ++ci) {
                        if (cancel->load() || g_stop.load()) { ok = false; break; }
                        const int eng = can_direct_stream_clause(clauses[ci]);
                        if (eng > 0) {
                            if (!stream_direct_clause(ci, clauses[ci], eng, pb_started, pb_t0, emitted_ms)) {
                                ok = false;
                                break;
                            }
                        } else {
                            auto item = synth_one_clause(ci, clauses[ci]);
                            total_ms += item.synth_ms;
                            total_s  += item.audio_s;
                            if (!pb_started) {
                                pb_started = true;
                                pb_t0 = std::chrono::steady_clock::now();
                                tracker->mark_playback_started();
                            }
                            if (ci > 0) {
                                if (!stream_pcm_deltas(gap.data(), gap.size())) { ok = false; break; }
                                emitted_ms += static_cast<double>(gap.size()) * 1000.0 / 24000.0;
                            }
                            const double cs = emitted_ms;
                            const double ce = cs + item.audio_s * 1000.0;
                            tracker->record_clause(clauses[ci], cs, ce);
                            emitted_ms = ce;
                            if (!stream_pcm_deltas(item.pcm.data(), item.pcm.size())) { ok = false; break; }
                        }
                    }
                } else {
                    ok = run_pipelined_clauses(
                        clauses,
                        synth_one_clause,
                        [&](const PipelinedClauseAudio & item) -> bool {
                            total_ms += item.synth_ms;
                            total_s  += item.audio_s;
                            tracker->mark_playback_started();
                            if (item.index > 0) {
                                if (!stream_pcm_deltas(gap.data(), gap.size())) return false;
                                emitted_ms += static_cast<double>(gap.size()) * 1000.0 / 24000.0;
                            }
                            const double clause_start_ms = emitted_ms;
                            const double clause_end_ms   = clause_start_ms + item.audio_s * 1000.0;
                            if (item.index < clauses.size()) {
                                tracker->record_clause(clauses[item.index], clause_start_ms, clause_end_ms);
                            }
                            emitted_ms = clause_end_ms;
                            return stream_pcm_deltas(item.pcm.data(), item.pcm.size());
                        },
                        cancel.get());
                }
            }

            if (cancel->load()) {
                std::fprintf(stderr, "[WS] /v1/realtime cancelled (%s %s)\n", session_id.c_str(), resp_id.c_str());
                finish_guard();
                return;
            }
            if (!ok) {
                finish_guard();
                return;
            }

            (void) send_event("response.audio_transcript.done",
                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id +
                              "\",\"output_index\":0,\"content_index\":0,\"transcript\":\"" + json_escape(full_transcript) + "\"");
            (void) send_event("response.audio.done",
                              "\"response_id\":\"" + resp_id + "\",\"item_id\":\"" + item_id + "\",\"output_index\":0,\"content_index\":0");
            (void) send_event("response.output_item.done",
                              "\"response_id\":\"" + resp_id + "\",\"output_index\":0,"
                              "\"item\":{\"id\":\"" + item_id + "\",\"object\":\"realtime.item\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\"}");
            const char * eng_nm = use_kokoro ? "kokoro-82m" : (use_kale ? "kale-nano" : "reverb-tts");
            std::ostringstream rf;
            rf << "\"response\":{\"id\":\"" << resp_id << "\",\"object\":\"realtime.response\",\"status\":\"completed\""
               << ",\"engine\":\"" << eng_nm << "\""
               << ",\"audio_s\":" << total_s << ",\"total_ms\":" << total_ms << cid_json << "}" << cid_json;
            (void) send_event("response.done", rf.str());
            if (!full_transcript.empty()) {
                state.record_agent_turn(full_transcript);
            }
            std::fprintf(stderr, "[WS] /v1/realtime TTS (%s engine=%s voice=%s llm=%d) audio=%.2fs in %.1f ms\n",
                         session_id.c_str(), eng_nm, r_voice.c_str(),
                         use_llm_bridge ? 1 : 0, total_s, total_ms);
            finish_guard();
        });
    };

    auto commit_input_audio = [&](const llama_voice::MoonshineResult * pre_res = nullptr) -> bool {
        if (!state.has_stt()) {
            input_pcm.clear();
            release_stt_stream();
            (void) send_event("error", "\"error\":{\"type\":\"server_error\",\"message\":\"STT not configured (pass --stt)\"}");
            return false;
        }
        const std::string item_id = "item_" + std::to_string(sid_num) + "_" + std::to_string(item_seq.fetch_add(1));
        if (!send_event("input_audio_buffer.committed", "\"item_id\":\"" + item_id + "\"")) return false;

        llama_voice::MoonshineResult res;
        uint32_t spk_sr = static_cast<uint32_t>(input_sr);
        const std::string rt_stt_lang = (state.stt_lang == "auto" && sess_lang == "en") ? std::string{} : sess_lang;
        if (rt_cohere_stream_active && (!pre_res || !rt_cohere_stream.shown_text.empty() || rt_cohere_stream.window_slides > 0)) {
            if (input_pcm.size() > rt_cohere_fed_samples) {
                const auto tail = std::span<const float>(
                    input_pcm.data() + rt_cohere_fed_samples,
                    input_pcm.size() - rt_cohere_fed_samples);
                (void) state.cohere_stream_push_locked(rt_cohere_stream, tail, static_cast<uint32_t>(input_sr));
                rt_cohere_fed_samples = input_pcm.size();
            }
            res = state.cohere_stream_finish_locked(rt_cohere_stream);
            rt_cohere_stream_active = false;
            rt_cohere_fed_samples   = 0;
            release_stt_stream();
        } else if (pre_res) {
            res = *pre_res;
            reset_rt_cohere_stream();
            release_stt_stream();
        } else if (iso_streaming) {
            auto denoised = state.iso_stream_finish_locked();
            iso_streaming = false;
            if (!denoised.empty()) {
                input_pcm.resize(denoised.size());
                for (size_t i = 0; i < denoised.size(); ++i) {
                    input_pcm[i] = static_cast<float>(denoised[i]) / 32768.0f;
                }
                spk_sr = 16000;
            }
            if (!input_pcm.empty()) {
                res = state.transcribe_locked(input_pcm, 16000, 0, true, rt_stt_lang);
            }
        } else if (stt_streaming) {
            res = state.stt_stream_finish_locked(rt_stt_lang);
            stt_streaming = false;
        } else if (!input_pcm.empty()) {
            res = state.transcribe_locked(input_pcm, static_cast<uint32_t>(input_sr), 0, true, rt_stt_lang);
        }
        llama_voice::SpeakerMatch spk_match{"unknown", 0.0f, 0.0f, {}, -1.0f};
        bool spk_identified = false;
        bool spk_blocked    = false;
        std::vector<float> spk_emb;
        double spk_speech_s = 0.0;
        float  spk_rms_dbfs = -96.0f;
        float  spk_clip_pct = 0.0f;
        std::string rt_guest_id;
        if ((state.has_enrolled_speakers() || (state.has_speaker_id() && state.speaker_auto_guest)) &&
            !input_pcm.empty() && !res.text.empty()) {
            spk_identified = state.identify_utterance_speaker_locked(
                input_pcm, spk_sr, spk_match, &spk_blocked, &spk_emb, &spk_speech_s, &spk_rms_dbfs, &spk_clip_pct);
        }
        if (!input_pcm.empty()) {
            rt_last_prosody = llama_voice::ProsodyAnalyzer::analyze(input_pcm, spk_sr);
        }
        if (spk_identified && !spk_blocked) {
            if (state.speaker_auto_adapt && !spk_emb.empty()) {
                (void) state.adapt_speaker_embedding_locked(
                    spk_match.name, spk_emb, spk_speech_s, spk_rms_dbfs, spk_clip_pct);
            }
            llama_voice::SpeakerMemoryWriteGate mg;
            mg.speaker    = spk_match.name;
            mg.score      = spk_match.score;
            mg.min_score  = 0.42f;
            mg.margin     = spk_match.margin;
            mg.min_margin = 0.08f;
            (void) state.speaker_memory.record_episode(mg, res.text, "realtime");
        } else if (!spk_blocked && state.speaker_auto_guest && !spk_emb.empty() && !res.text.empty()) {
            auto gr = state.observe_guest_embedding_locked(
                spk_emb, spk_speech_s, spk_rms_dbfs, spk_clip_pct, "realtime", res.text);
            if (gr.matched_or_created && !gr.guest_id.empty()) {
                rt_guest_id = gr.guest_id;
                llama_voice::SpeakerMemoryWriteGate mg;
                mg.speaker    = rt_guest_id;
                mg.score      = gr.score;
                mg.min_score  = 0.50f;
                mg.margin     = 1.0f;
                mg.min_margin = 0.08f;
                (void) state.speaker_memory.record_episode(mg, res.text, "realtime");
            }
        }
        rt_last_speaker = spk_identified ? spk_match.name : rt_guest_id;
        rt_stt_stab.reset();
        reset_rt_cohere_stream();
        rt_spec_prefill_fired = false;
        input_pcm.clear();
        if (rt_dpdf_state) {
            state.dpdfnet.stream_reset(*rt_dpdf_state, 16000);
        }

        // Optional multi-turn Sidechat ChatterGate on /v1/realtime (ignores TV / side-table chatter!)
        if ((sess_chatter_gate && state.chatter_gate && !res.text.empty()) || spk_blocked) {
            std::string kept = res.text;
            std::string gnote;
            if (spk_blocked) {
                kept.clear();
                gnote = "self-voice blocked";
            } else {
                llama_voice::ChatterGateContext gctx;
                gctx.in_followup_window = true;
                gctx.speaker            = spk_identified ? spk_match.name : "Speaker 1";
                gctx.over_agent         = resp_active.load() ? 1 : 0;
                gctx.asr_has_confidence = !state.stt_is_whisper && !res.tokens.empty();
                gctx.asr_avg_logprob    = res.avg_logprob;
                {
                    std::lock_guard<std::mutex> clk(chat_mu);
                    const size_t start_i = (chat_history.size() > 6) ? (chat_history.size() - 6) : 0;
                    for (size_t ci = start_i; ci < chat_history.size(); ++ci) {
                        const auto & cm = chat_history[ci];
                        gctx.history.push_back(llama_voice::SidechatTurn{
                            cm.role == "assistant" ? std::string{} : std::string("Speaker 1"),
                            cm.content,
                            cm.role == "assistant"
                        });
                    }
                }
                auto [k, n] = state.chatter_gate->check(res.text, &state.transcript_rules, gctx);
                kept  = std::move(k);
                gnote = std::move(n);
            }
            if (kept.empty()) {
                last_user_text.clear();
                std::ostringstream ig;
                ig << "\"item_id\":\"" << item_id << "\",\"transcript\":\"" << json_escape(res.text)
                   << "\",\"reason\":\"" << json_escape(gnote) << "\"";
                if (!send_event("conversation.item.input_audio_transcription.ignored", ig.str())) return false;
                std::fprintf(stderr, "[WS] /v1/realtime IGNORED (%s %s) -> %s\n",
                             session_id.c_str(), gnote.c_str(), res.text.c_str());
                return true;
            }
        }

        if (spk_identified && (state.has_llm() || state.speaker_tag_transcript)) {
            llama_voice::SpeakerPersonCard sc;
            const bool hc = state.get_speaker_card_cached(spk_match.name, sc);
            const std::string disp = (hc && !sc.display_name.empty()) ? sc.display_name : spk_match.name;
            const std::string mctx = state.speaker_memory.query_context(spk_match.name, disp, res.text, 5, 3, 560);
            last_user_text = "[Speaker: " + disp + "]";
            if (!mctx.empty()) last_user_text += " " + mctx;
            last_user_text += " " + res.text;
        } else if (!rt_guest_id.empty() && state.has_llm()) {
            const std::string mctx = state.speaker_memory.query_context(rt_guest_id, rt_guest_id, res.text, 3, 2, 360);
            last_user_text = "[Speaker: " + rt_guest_id + "]";
            if (!mctx.empty()) last_user_text += " " + mctx;
            last_user_text += " " + res.text;
        } else {
            last_user_text = res.text;
        }
        if (!res.text.empty()) {
            state.record_user_turn(spk_identified ? spk_match.name : (!rt_guest_id.empty() ? rt_guest_id : "Speaker 1"), res.text);
        }

        std::ostringstream fields;
        fields << "\"item_id\":\"" << item_id << "\",\"content_index\":0"
               << ",\"transcript\":\"" << json_escape(res.text) << "\"";
        if (state.has_enrolled_speakers() || !rt_guest_id.empty()) {
            fields << ",\"speaker\":\"" << json_escape(spk_identified ? spk_match.name : (!rt_guest_id.empty() ? rt_guest_id : spk_match.name)) << "\""
                   << ",\"speaker_score\":" << spk_match.score
                   << ",\"speaker_margin\":" << spk_match.margin;
            if (!rt_guest_id.empty()) {
                fields << ",\"guest_id\":\"" << json_escape(rt_guest_id) << "\"";
            }
            llama_voice::SpeakerPersonCard spk_card;
            if (spk_identified && state.get_speaker_card_cached(spk_match.name, spk_card)) {
                fields << ",\"speaker_card\":" << ServerState::speaker_card_to_json(spk_card);
            }
        }
        fields << ",\"audio_s\":" << res.audio_s
               << ",\"encode_ms\":" << res.encode_ms
               << ",\"decode_ms\":" << res.decode_ms
               << ",\"total_ms\":" << res.total_ms;
        if (!send_event("conversation.item.input_audio_transcription.completed", fields.str())) return false;
        std::fprintf(stderr, "[WS] /v1/realtime STT (%s%s%s) audio=%.2fs in %.1f ms -> %s\n",
                     session_id.c_str(),
                     spk_identified ? " spk=" : "",
                     spk_identified ? spk_match.name.c_str() : "",
                     res.audio_s, res.total_ms, res.text.c_str());
        return true;
    };

    auto serialize_delegated_tasks_json = [&]() -> std::string {
        const auto list = state.task_delegator.snapshot();
        std::ostringstream js;
        js << "\"active_count\":" << state.task_delegator.active_count()
           << ",\"pending_speech_count\":" << state.task_delegator.pending_speech_count()
           << ",\"tasks\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) js << ",";
            const auto & t = list[i];
            js << "{\"id\":\"" << json_escape(t.id)
               << "\",\"label\":\"" << json_escape(t.label)
               << "\",\"status\":\"" << llama_voice::delegated_task_status_name(t.status)
               << "\",\"progress_pct\":" << t.progress_pct
               << ",\"latest_message\":\"" << json_escape(t.latest_message)
               << "\",\"result_text\":\"" << json_escape(t.result_text)
               << "\",\"ack_spoken\":" << (t.ack_spoken ? "true" : "false")
               << ",\"final_spoken\":" << (t.final_spoken ? "true" : "false")
               << ",\"progress_min_interval_ms\":" << t.progress_min_interval_ms << "}";
        }
        js << "]";
        return js.str();
    };

    auto drain_quiet_announcements = [&](bool room_is_quiet) {
        if (resp_active.load() || !state.has_tts()) return;
        llama_voice::SpokenTaskUpdate upd;
        if (state.task_delegator.pop_ready_speech(
                upd, ServerState::now_ms(), room_is_quiet, /*assistant_speaking=*/false, session_id)) {
            state.delegated_tasks_spoken.fetch_add(1, std::memory_order_relaxed);
            std::ostringstream tf;
            tf << "\"task_id\":\"" << json_escape(upd.task_id)
               << "\",\"label\":\"" << json_escape(upd.label)
               << "\",\"kind\":\"" << json_escape(upd.kind)
               << "\",\"progress_pct\":" << upd.progress_pct
               << ",\"urgency\":\"" << json_escape(upd.urgency)
               << "\",\"text\":\"" << json_escape(upd.text) << "\"";
            (void) send_event("task.spoken", tf.str());
            launch_response(upd.text, upd.voice.empty() ? sess_voice : upd.voice, sess_model, false);
            return;
        }
        if (room_is_quiet) {
            ServerState::ProactiveTurn pt;
            if (state.pop_proactive(pt)) {
                state.proactive_last_spoken_ms.store(ServerState::now_ms(), std::memory_order_relaxed);
                state.proactive_turns_spoken.fetch_add(1, std::memory_order_relaxed);
                (void) send_event("proactive.spoken",
                                  "\"urgency\":\"" + json_escape(pt.urgency) +
                                  "\",\"text\":\"" + json_escape(pt.text) + "\"");
                launch_response(pt.text, pt.voice.empty() ? sess_voice : pt.voice, sess_model, false);
            }
        }
    };

    on_ws_idle_tick = [&]() {
        drain_quiet_announcements(/*room_is_quiet=*/!vad_in_speech);
    };

    if (!send_event("session.created", "\"session\":" + make_session_json())) {
        close_socket(fd);
        return;
    }
    std::fprintf(stderr, "[WS] /v1/realtime connected (%s voice=%s model=%s llm=%d)\n",
                 session_id.c_str(), sess_voice.c_str(), sess_model.c_str(), state.has_llm() ? 1 : 0);

    llama_voice::ws::Opcode op = llama_voice::ws::Opcode::Text;
    std::string payload;
    while (!g_stop.load() && llama_voice::ws::read_message(recv_exact, send_fn_locked, op, payload)) {
        if (op == llama_voice::ws::Opcode::Close) {
            (void) llama_voice::ws::write_frame(send_fn_locked, llama_voice::ws::Opcode::Close, nullptr, 0);
            break;
        }
        if (op != llama_voice::ws::Opcode::Text) {
            continue;
        }

        std::string ev_type;
        if (!json_get_string(payload, "type", ev_type)) {
            (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"missing event type\"}");
            continue;
        }

        if (ev_type == "session.update") {
            std::string s;
            double d = 0.0;
            bool b = false;
            if (json_get_string(payload, "voice", s) && !s.empty()) sess_voice = s;
            if (json_get_string(payload, "model", s) && !s.empty()) sess_model = s;
            if (json_get_string(payload, "language", s)) {
                sess_lang = llama_voice::VoiceDirectives::normalize_tts_language(s);
            }
            if (json_get_string(payload, "instructions", s)) sess_instructions = s;
            if (json_get_number(payload, "input_sample_rate", d) && (d == 16000.0 || d == 24000.0 || d == 8000.0 || d == 48000.0)) {
                input_sr = static_cast<int>(d);
            }
            if (json_get_number(payload, "speed", d) && d > 0.25 && d < 4.0) {
                sess_speed = static_cast<float>(d);
            }
            if (json_get_bool(payload, "studio_fx", b)) {
                sess_fx = b;
            }
            // Server-side VAD configuration (OpenAI Realtime turn_detection)
            if (payload.find("\"server_vad\"") != std::string::npos) {
                server_vad_enabled = true;
            } else if (payload.find("\"turn_detection\":null") != std::string::npos ||
                       payload.find("\"turn_detection\": null") != std::string::npos ||
                       payload.find("\"turn_detection\":\"none\"") != std::string::npos) {
                server_vad_enabled = false;
            }
            if (json_get_number(payload, "threshold", d) && d > 0.0005 && d < 0.99) {
                vad_threshold = static_cast<float>(d);
                if (state.has_vad() && d >= 0.05) {
                    vad_prob_threshold = static_cast<float>(d);
                }
            }
            if (json_get_string(payload, "turn_style", s) && !s.empty()) {
                llama_voice::TurnStyle ts = llama_voice::TurnStyle::Balanced;
                if (llama_voice::parse_turn_style(s, ts)) {
                    turn_ctrl.set_style(ts);
                    vad_silence_ms     = turn_ctrl.config().silence_ms;
                    vad_eff_silence_ms = vad_silence_ms;
                    vad_min_speech_ms  = turn_ctrl.config().min_speech_ms;
                }
            }
            if (json_get_number(payload, "barge_in_min_ms", d) && d >= 0.0 && d <= 2000.0) {
                auto tc_cfg = turn_ctrl.config();
                tc_cfg.min_user_speech_frames = static_cast<int>(std::lround(d / tc_cfg.frame_ms));
                turn_ctrl.set_config(tc_cfg);
            }
            if (json_get_number(payload, "barge_in_grace_ms", d) && d >= 0.0 && d <= 1000.0) {
                auto tc_cfg = turn_ctrl.config();
                tc_cfg.speech_grace_frames = static_cast<int>(std::lround(d / tc_cfg.frame_ms));
                turn_ctrl.set_config(tc_cfg);
            }
            if (json_get_number(payload, "silence_duration_ms", d) && d >= 100.0 && d <= 5000.0) {
                vad_silence_ms     = d;
                vad_eff_silence_ms = d;
            }
            if (json_get_bool(payload, "smart_eos", b)) {
                vad_smart_eos = b;
            }
            if (json_get_bool(payload, "create_response", b)) {
                vad_auto_respond = b;
            }
            if (json_get_bool(payload, "chatter_gate", b)) {
                sess_chatter_gate = b;
            }
            if (json_get_string(payload, "stt_stream_latency", s) && !s.empty()) {
                llama_voice::CohereAsrStreamLatency lp = rt_stream_latency;
                if (llama_voice::parse_cohere_stream_latency(s, lp)) {
                    rt_stream_latency = lp;
                }
            }
            if (!send_event("session.updated", "\"session\":" + make_session_json())) break;
        } else if (ev_type == "input_audio_buffer.append") {
            std::string b64;
            if (!json_get_string(payload, "audio", b64)) {
                (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"missing base64 audio\"}");
                continue;
            }
            const auto bytes = llama_voice::ws::base64_decode(b64);
            const size_t n_samp = bytes.size() / 2u;
            if (n_samp > 0u) {
                const auto * raw_s16 = reinterpret_cast<const int16_t *>(bytes.data());
                std::vector<int16_t> aec_s16;
                std::span<const int16_t> proc_s16(raw_s16, n_samp);
                if (rt_aec && input_sr == 16000 && state.playback_ref_ring.is_playing(ServerState::now_ms())) {
                    std::vector<float> ref_f;
                    state.playback_ref_ring.read_reference(rt_aec_cursor, proc_s16.size(), ServerState::now_ms(), ref_f);
                    std::vector<int16_t> ref_pcm(ref_f.size());
                    for (size_t i = 0; i < ref_f.size(); ++i) {
                        ref_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(ref_f[i] * 32767.0f, -32768.0f, 32767.0f)));
                    }
                    aec_s16 = rt_aec->process_pcm16(proc_s16, ref_pcm);
                    if (!aec_s16.empty()) {
                        proc_s16 = aec_s16;
                        state.update_live_aec_stats(rt_aec->stats());
                    }
                }
                const size_t old_sz = input_pcm.size();
                double sum_sq = 0.0;
                size_t appended = 0;
                if (rt_dpdf_state && input_sr == 16000) {
                    auto clean_f = state.dpdfnet.stream_push_and_pop_f32(proc_s16, *rt_dpdf_state, state.audio_filter_blend);
                    appended = clean_f.size();
                    input_pcm.insert(input_pcm.end(), clean_f.begin(), clean_f.end());
                    for (float v : clean_f) sum_sq += static_cast<double>(v) * static_cast<double>(v);
                } else {
                    appended = proc_s16.size();
                    input_pcm.resize(old_sz + appended);
                    for (size_t i = 0; i < appended; ++i) {
                        const float v = static_cast<float>(proc_s16[i]) / 32768.0f;
                        input_pcm[old_sz + i] = v;
                        sum_sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                }
                if (appended == 0) continue;
                const double rms      = std::sqrt(sum_sq / static_cast<double>(appended));
                const double chunk_ms = (static_cast<double>(appended) * 1000.0) / static_cast<double>(input_sr);
                vad_total_audio_ms   += chunk_ms;

                if (state.has_stt() && input_sr == 16000) {
                    if (rt_dpdf_state) {
                        if (!stt_streaming && old_sz == 0 && !state.stt_is_whisper) {
                            stt_streaming = state.stt_stream_acquire();
                        }
                        if (stt_streaming) {
                            state.stt_stream_push_locked(std::span<const float>(input_pcm.data() + old_sz, appended));
                        }
                    } else if (state.has_isolator()) {
                        if (!iso_streaming && old_sz == 0) {
                            iso_streaming = state.iso_stream_acquire();
                        }
                        if (iso_streaming) {
                            state.iso_stream_push_locked(proc_s16);
                        }
                    } else if (!state.audio_filter) {
                        if (!stt_streaming && old_sz == 0) {
                            stt_streaming = state.stt_stream_acquire();
                        }
                        if (stt_streaming) {
                            state.stt_stream_push_locked(std::span<const float>(input_pcm.data() + old_sz, appended));
                        }
                    }
                }

                // Real-time server_vad turn detection + style-aware barge-in (AmphionLive + LPS-TC)!
                // Uses native Silero VAD v5 GGUF (32ms neural speech prob) when loaded, else RMS energy fallback.
                if (server_vad_enabled) {
                    auto handle_vad_step = [&](float speech_prob, bool is_speech, double step_ms,
                                               std::span<const float> step_pcm) -> bool {
                        // Feed causal 16 kHz stereo / VA-hint stream for Engine #16 (Srota-Turn)
                        if (state.has_srota_turn() && !step_pcm.empty()) {
                            rt_srota_stream.push_audio(step_pcm, {}, resp_active.load());
                        }
                        llama_voice::NeuralTurnDecision ntd;
                        bool has_ntd = false;
                        if (state.has_srota_turn() && rt_srota_stream.ready() &&
                            (vad_total_audio_ms - rt_last_srota_ms) >= 160.0 &&
                            (resp_active.load() || vad_in_speech)) {
                            rt_last_srota_ms = vad_total_audio_ms;
                            llama_voice::SrotaTurnResult sres;
                            {
                                std::lock_guard<std::mutex> lk(state.use_gpu_for_srota_turn() ? state.synth_mu : state.srota_turn_mu);
                                sres = rt_srota_stream.evaluate(state.srota_turn, state.srota_turn_va_hint);
                            }
                            if (sres.n_frames > 0) {
                                ntd = turn_ctrl.observe_neural_turn(
                                    sres.latest_user_eot(), sres.latest_user_int(),
                                    resp_active.load(), is_speech,
                                    vad_in_speech && vad_speech_ms >= vad_min_speech_ms,
                                    vad_silence_acc_ms);
                                has_ntd = true;
                            }
                        }

                        if (resp_active.load()) {
                            // If Engine #16 Srota-Turn is active, use neural backchannel vs interruption discrimination!
                            if (has_ntd && ntd.is_backchannel) {
                                char bc_buf[192];
                                std::snprintf(bc_buf, sizeof(bc_buf),
                                              "\"action\":\"BC\",\"neural\":true,\"style\":\"%s\",\"p_int\":%.4f,\"p_eot\":%.4f",
                                              llama_voice::turn_style_name(turn_ctrl.config().style),
                                              static_cast<double>(ntd.p_int), static_cast<double>(ntd.p_eot));
                                (void) send_event("turn.decision", bc_buf);
                                return true; // Keep playing smoothly through "mm-hm" / "yeah"!
                            }
                            const auto bi = turn_ctrl.advance_barge_in(
                                speech_prob, /*assistant_speaking=*/true, is_speech);
                            const bool neural_bi = (has_ntd && ntd.fire_barge_in);
                            if (!neural_bi && bi.holding) {
                                turn_ctrl.deferred().push(step_pcm);
                                return true;
                            }
                            if (neural_bi || bi.fired) {
                                join_or_cancel_response(/*do_cancel=*/true, /*emit_cancelled_ev=*/true);
                                const size_t replayed = turn_ctrl.deferred().size();
                                input_pcm.clear();
                                turn_ctrl.deferred().drain_into(input_pcm);
                                if (!step_pcm.empty()) {
                                    input_pcm.insert(input_pcm.end(), step_pcm.begin(), step_pcm.end());
                                }
                                vad_in_speech      = true;
                                vad_speech_ms      = std::max(
                                    step_ms,
                                    static_cast<double>(turn_ctrl.config().min_user_speech_frames) * step_ms);
                                vad_silence_acc_ms = 0.0;
                                vad_smart_checked  = false;
                                vad_eff_silence_ms = vad_silence_ms;
                                rt_stt_stab.reset();
                                reset_rt_cohere_stream();
                                rt_spec_prefill_fired = false;
                                char td_buf[256];
                                std::snprintf(
                                    td_buf, sizeof(td_buf),
                                    "\"action\":\"BI\",\"neural\":%s,\"style\":\"%s\",\"yield_score\":%.4f,\"p_int\":%.4f,\"replayed_samples\":%zu",
                                    neural_bi ? "true" : "false",
                                    llama_voice::turn_style_name(turn_ctrl.config().style),
                                    static_cast<double>(bi.yield_score),
                                    static_cast<double>(ntd.p_int),
                                    replayed);
                                (void) send_event("turn.decision", td_buf);
                                (void) send_event("input_audio_buffer.speech_started",
                                                  "\"audio_start_ms\":" + std::to_string(static_cast<int64_t>(vad_total_audio_ms)));
                                return true;
                            }
                            turn_ctrl.deferred().discard();
                            return true;
                        }

                        if (is_speech) {
                            vad_speech_ms      += step_ms;
                            vad_silence_acc_ms  = 0.0;
                            vad_smart_checked   = false;
                            vad_eff_silence_ms  = vad_silence_ms;
                            if (!vad_in_speech && vad_speech_ms >= 60.0) {
                                vad_in_speech = true;
                                rt_stt_stab.reset();
                                reset_rt_cohere_stream();
                                rt_spec_prefill_fired = false;
                                (void) send_event("input_audio_buffer.speech_started",
                                                  "\"audio_start_ms\":" + std::to_string(static_cast<int64_t>(vad_total_audio_ms)));
                            }
                            auto maybe_fire_spec_prefill = [&](const std::string & confirmed_txt, bool force_ready) {
                                if (!state.speculative_prefill || !state.has_llm() || rt_spec_prefill_fired || confirmed_txt.empty()) return;
                                size_t n_words = 0;
                                bool in_w = false;
                                for (unsigned char ch : confirmed_txt) {
                                    if (std::isspace(ch)) in_w = false;
                                    else if (!in_w) { in_w = true; ++n_words; }
                                }
                                const bool want_pre = force_ready || n_words >= 3 || (has_ntd && ntd.speculative_prefill_ready);
                                if (!want_pre) return;
                                rt_spec_prefill_fired = true;
                                state.speculative_prefills_fired.fetch_add(1, std::memory_order_relaxed);
                                std::vector<llama_voice::ChatMessage> pmsgs;
                                if (!sess_instructions.empty()) pmsgs.push_back({"system", sess_instructions});
                                {
                                    std::lock_guard<std::mutex> clk(chat_mu);
                                    for (const auto & m : chat_history) pmsgs.push_back(m);
                                }
                                pmsgs.push_back({"user", confirmed_txt});
                                const auto pcfg = state.llm_cfg;
                                std::thread([pcfg, pmsgs = std::move(pmsgs)]() {
                                    (void) llama_voice::prewarm_chat_prefix(pcfg, pmsgs, 2000);
                                }).detach();
                            };

                            // Streaming Partial STT: Native Cohere AlignAtt + 0.32 s pad (single-pass, never revised,
                            // 30 s sliding window) with LocalAgreement-2 fallback for Moonshine / --no-cohere-alignatt!
                            if (vad_in_speech && use_rt_cohere_alignatt()) {
                                if (!rt_cohere_stream_active) {
                                    reset_rt_cohere_stream();
                                    rt_cohere_stream_active = true;
                                }
                                if (input_pcm.size() > rt_cohere_fed_samples) {
                                    const auto fresh = std::span<const float>(
                                        input_pcm.data() + rt_cohere_fed_samples,
                                        input_pcm.size() - rt_cohere_fed_samples);
                                    rt_cohere_fed_samples = input_pcm.size();
                                    auto updates = state.cohere_stream_push_locked(
                                        rt_cohere_stream, fresh, static_cast<uint32_t>(input_sr));
                                    for (const auto & u : updates) {
                                        if (!u.new_text.empty()) {
                                            char mbuf[128];
                                            std::snprintf(mbuf, sizeof(mbuf), ",\"mode\":\"alignatt\",\"compute_ms\":%.1f,\"window_slides\":%d",
                                                          u.compute_ms, u.window_slides);
                                            (void) send_event("conversation.item.input_audio_transcription.delta",
                                                              "\"confirmed\":\"" + json_escape(u.text) +
                                                              "\",\"tentative\":\"\",\"delta\":\"" + json_escape(u.new_text) +
                                                              "\",\"revised\":false,\"prev_tentative\":\"\"" + mbuf);
                                            maybe_fire_spec_prefill(u.text, false);
                                        }
                                    }
                                }
                            } else if (vad_in_speech && state.has_stt() && !state.stt_is_whisper &&
                                !iso_streaming && input_pcm.size() >= static_cast<size_t>(input_sr / 2) &&
                                (vad_total_audio_ms - rt_last_partial_ms) >= 320.0) {
                                rt_last_partial_ms = vad_total_audio_ms;
                                auto part = state.transcribe_locked(input_pcm, static_cast<uint32_t>(input_sr), 0, true, "", 0.32f);
                                if (!part.text.empty()) {
                                    auto upd = rt_stt_stab.update(part.text);
                                    if (upd.changed) {
                                        (void) send_event("conversation.item.input_audio_transcription.delta",
                                                          "\"confirmed\":\"" + json_escape(upd.confirmed_text) +
                                                          "\",\"tentative\":\"" + json_escape(upd.tentative_tail) +
                                                          "\",\"delta\":\"" + json_escape(upd.newly_confirmed) +
                                                          "\",\"revised\":" + std::string(upd.revised ? "true" : "false") +
                                                          ",\"prev_tentative\":\"" + json_escape(upd.prev_tentative) + "\"");
                                    }
                                    maybe_fire_spec_prefill(upd.confirmed_text, upd.ready_for_prefill);
                                }
                            }
                        } else if (vad_in_speech) {
                            vad_silence_acc_ms += step_ms;
                            bool smart_triggered = (has_ntd && ntd.fire_end_of_turn);
                            llama_voice::MoonshineResult smart_peek;
                            if (!smart_triggered && vad_smart_eos && !vad_smart_checked && state.has_stt() && !state.stt_is_whisper &&
                                !iso_streaming && vad_silence_ms >= 450.0 && vad_speech_ms >= 350.0 &&
                                vad_silence_acc_ms >= std::min(320.0, vad_silence_ms * 0.55) && !input_pcm.empty()) {
                                vad_smart_checked = true;
                                if (rt_cohere_stream_active && rt_cohere_stream.window_slides > 0) {
                                    if (llama_voice::StreamChunker::is_utterance_complete(rt_cohere_stream.shown_text)) {
                                        smart_triggered = true;
                                    }
                                } else {
                                    smart_peek = state.transcribe_locked(input_pcm, static_cast<uint32_t>(input_sr), 0, true, "", 0.32f);
                                    if (llama_voice::StreamChunker::is_utterance_complete(smart_peek.text)) {
                                        smart_triggered = true;
                                    } else if (!smart_peek.text.empty()) {
                                        vad_eff_silence_ms = std::min(2200.0, vad_silence_ms + turn_ctrl.config().smart_eos_extend_ms);
                                    }
                                }
                            }
                            if (smart_triggered || vad_silence_acc_ms >= vad_eff_silence_ms) {
                                const bool enough = (vad_speech_ms >= vad_min_speech_ms);
                                const bool neural_eot = (has_ntd && ntd.fire_end_of_turn);
                                vad_in_speech      = false;
                                vad_speech_ms      = 0.0;
                                vad_silence_acc_ms = 0.0;
                                vad_smart_checked  = false;
                                vad_eff_silence_ms = vad_silence_ms;
                                neural_vad_state.reset();
                                (void) send_event("input_audio_buffer.speech_stopped",
                                                  "\"audio_end_ms\":" + std::to_string(static_cast<int64_t>(vad_total_audio_ms)) +
                                                  ",\"smart_eos\":" + std::string(smart_triggered ? "true" : "false") +
                                                  ",\"neural_eot\":" + std::string(neural_eot ? "true" : "false"));
                                if (enough) {
                                    char eot_buf[224];
                                    std::snprintf(eot_buf, sizeof(eot_buf),
                                                  "\"action\":\"NTT\",\"neural\":%s,\"style\":\"%s\",\"smart_eos\":%s,\"p_eot\":%.4f",
                                                  neural_eot ? "true" : "false",
                                                  llama_voice::turn_style_name(turn_ctrl.config().style),
                                                  smart_triggered ? "true" : "false",
                                                  static_cast<double>(ntd.p_eot));
                                    (void) send_event("turn.decision", eot_buf);
                                    if (!commit_input_audio((smart_triggered && !smart_peek.text.empty()) ? &smart_peek : nullptr)) return false;
                                    if (vad_auto_respond && !last_user_text.empty() && state.has_tts()) {
                                        launch_response(state.has_llm() ? std::string{} : last_user_text,
                                                        sess_voice, sess_model, state.has_llm());
                                    }
                                } else {
                                    input_pcm.clear();
                                    reset_rt_cohere_stream();
                                    release_stt_stream();
                                }
                            }
                        } else {
                            // Room is quiet: drain delegated background task updates or proactive announcements without talk-over
                            drain_quiet_announcements(/*room_is_quiet=*/true);
                            // Trim pre-speech idle buffer to at most 400 ms prefix padding
                            const size_t max_pad = static_cast<size_t>(input_sr) * 2u / 5u;
                            if (!stt_streaming && !iso_streaming && input_pcm.size() > max_pad) {
                                input_pcm.erase(input_pcm.begin(), input_pcm.end() - static_cast<ptrdiff_t>(max_pad));
                            }
                            vad_speech_ms = 0.0;
                        }
                        return true;
                    };

                    if (state.has_vad()) {
                        const float * src_p = input_pcm.data() + old_sz;
                        if (input_sr == 16000) {
                            vad_pcm16k_buf.insert(vad_pcm16k_buf.end(), src_p, src_p + appended);
                        } else {
                            const size_t out_n = std::max<size_t>(1, (appended * 16000u) / static_cast<size_t>(input_sr));
                            const size_t base_v = vad_pcm16k_buf.size();
                            vad_pcm16k_buf.resize(base_v + out_n);
                            for (size_t i = 0; i < out_n; ++i) {
                                const double pos = (static_cast<double>(i) * static_cast<double>(input_sr)) / 16000.0;
                                const size_t i0 = std::min(appended - 1, static_cast<size_t>(pos));
                                const size_t i1 = std::min(appended - 1, i0 + 1);
                                const double fr = pos - static_cast<double>(i0);
                                vad_pcm16k_buf[base_v + i] = static_cast<float>(src_p[i0] * (1.0 - fr) + src_p[i1] * fr);
                            }
                        }
                        bool ws_ok = true;
                        size_t off = 0;
                        while (off + 512u <= vad_pcm16k_buf.size()) {
                            const auto step_span = std::span<const float>(vad_pcm16k_buf.data() + off, 512u);
                            const float prob = state.vad.process_chunk(step_span, neural_vad_state);
                            off += 512u;
                            if (!handle_vad_step(prob, prob >= vad_prob_threshold, 32.0, step_span)) {
                                ws_ok = false;
                                break;
                            }
                        }
                        if (off > 0) {
                            vad_pcm16k_buf.erase(vad_pcm16k_buf.begin(), vad_pcm16k_buf.begin() + static_cast<ptrdiff_t>(off));
                        }
                        if (!ws_ok) break;
                    } else {
                        const float rms_prob = std::clamp(static_cast<float>(rms) / std::max(1e-4f, vad_threshold * 2.0f), 0.0f, 1.0f);
                        const auto chunk_span = std::span<const float>(input_pcm.data() + old_sz, appended);
                        if (!handle_vad_step(rms_prob, rms >= vad_threshold, chunk_ms, chunk_span)) break;
                    }
                }
            }
        } else if (ev_type == "input_audio_buffer.clear") {
            input_pcm.clear();
            vad_pcm16k_buf.clear();
            neural_vad_state.reset();
            turn_ctrl.on_response_finished();
            vad_in_speech = false;
            vad_speech_ms = 0.0;
            vad_silence_acc_ms = 0.0;
            vad_smart_checked = false;
            vad_eff_silence_ms = vad_silence_ms;
            reset_rt_cohere_stream();
            release_stt_stream();
            if (!send_event("input_audio_buffer.cleared")) break;
        } else if (ev_type == "input_audio_buffer.commit") {
            if (!commit_input_audio()) break;
        } else if (ev_type == "conversation.item.create") {
            std::string txt;
            if (json_get_string(payload, "text", txt) && !txt.empty()) {
                last_user_text = txt;
            }
            const std::string item_id = "item_" + std::to_string(sid_num) + "_" + std::to_string(item_seq.fetch_add(1));
            std::ostringstream fields;
            fields << "\"item\":{\"id\":\"" << item_id << "\",\"object\":\"realtime.item\",\"type\":\"message\",\"role\":\"user\""
                   << ",\"content\":[{\"type\":\"input_text\",\"text\":\"" << json_escape(last_user_text) << "\"}]}";
            if (!send_event("conversation.item.created", fields.str())) break;
        } else if (ev_type == "response.create") {
            if (!state.has_tts()) {
                (void) send_event("error", "\"error\":{\"type\":\"server_error\",\"message\":\"TTS not configured\"}");
                continue;
            }
            std::string explicit_text;
            std::string r_voice = sess_voice;
            std::string r_model = sess_model;
            std::string r_lang  = sess_lang;
            std::string client_id;
            (void) json_get_string(payload, "voice", r_voice);
            (void) json_get_string(payload, "model", r_model);
            (void) json_get_string(payload, "language", r_lang);
            (void) json_get_string(payload, "client_id", client_id);
            const bool has_explicit_text = json_get_string(payload, "text", explicit_text) && !explicit_text.empty();
            bool use_llm = !has_explicit_text && state.has_llm() && !last_user_text.empty();
            if (!has_explicit_text && !use_llm) {
                if (!json_get_string(payload, "instructions", explicit_text) || explicit_text.empty()) {
                    explicit_text = !last_user_text.empty() ? last_user_text : sess_instructions;
                }
            }
            if (!use_llm && explicit_text.empty()) {
                (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"no text to synthesize (pass text/instructions or create/commit an item first)\"}");
                continue;
            }
            launch_response(std::move(explicit_text), std::move(r_voice), std::move(r_model), use_llm, std::move(client_id), std::move(r_lang));
        } else if (ev_type == "response.cancel") {
            double played_ms = -1.0;
            if (!json_get_number(payload, "played_ms", played_ms)) {
                (void) json_get_number(payload, "audio_end_ms", played_ms);
            }
            const bool was_active = resp_active.load() || !active_resp_id.empty();
            (void) join_or_cancel_response(/*do_cancel=*/true, /*emit_cancelled_ev=*/true, played_ms);
            if (!was_active) {
                if (!send_event("response.cancelled")) break;
            }
        } else if (ev_type == "conversation.item.truncate") {
            std::string req_item_id;
            double audio_end_ms = -1.0;
            (void) json_get_string(payload, "item_id", req_item_id);
            (void) json_get_number(payload, "audio_end_ms", audio_end_ms);
            if (audio_end_ms < 0.0) (void) json_get_number(payload, "played_ms", audio_end_ms);
            llama_voice::BargeInTruncation tr;
            std::string eff_item_id = req_item_id;
            if (resp_active.load() || !active_resp_id.empty()) {
                if (eff_item_id.empty()) eff_item_id = active_item_id;
                tr = join_or_cancel_response(/*do_cancel=*/true, /*emit_cancelled_ev=*/true, audio_end_ms);
            } else if (last_barge_tracker && (req_item_id.empty() || req_item_id == last_item_id)) {
                eff_item_id = last_item_id;
                tr = last_barge_tracker->compute_truncation(audio_end_ms);
                // Update the most recent assistant message in chat_history to heard words only
                std::lock_guard<std::mutex> clk(chat_mu);
                for (auto it = chat_history.rbegin(); it != chat_history.rend(); ++it) {
                    if (it->role == "assistant") {
                        it->content = tr.spoken_text.empty()
                            ? std::string("[interrupted before speaking]")
                            : tr.spoken_text;
                        break;
                    }
                }
            }
            std::ostringstream tf;
            tf << "\"item_id\":\"" << json_escape(eff_item_id) << "\""
               << ",\"content_index\":0"
               << ",\"audio_end_ms\":" << tr.played_ms
               << ",\"total_audio_ms\":" << tr.total_audio_ms
               << ",\"truncated\":" << (tr.truncated ? "true" : "false")
               << ",\"spoken_text\":\"" << json_escape(tr.spoken_text) << "\""
               << ",\"unspoken_text\":\"" << json_escape(tr.unspoken_text) << "\"";
            if (!send_event("conversation.item.truncated", tf.str())) break;
        } else if (ev_type == "task.create") {
            std::string label, ack_text, voice, explicit_id;
            double interval_ms = 8000.0;
            (void) json_get_string(payload, "label", label);
            (void) json_get_string(payload, "ack_text", ack_text);
            (void) json_get_string(payload, "voice", voice);
            (void) json_get_string(payload, "task_id", explicit_id);
            (void) json_get_number(payload, "progress_min_interval_ms", interval_ms);
            bool ack_queued = false;
            const std::string tid = state.task_delegator.create_task(
                label, ack_text, voice, session_id, static_cast<int>(interval_ms),
                ServerState::now_ms(), &ack_queued, explicit_id);
            std::ostringstream tf;
            tf << "\"task_id\":\"" << json_escape(tid)
               << "\",\"label\":\"" << json_escape(label.empty() ? "Background task" : label)
               << "\",\"status\":\"running\",\"ack_queued\":" << (ack_queued ? "true" : "false")
               << ",\"active_count\":" << state.task_delegator.active_count();
            if (!send_event("task.started", tf.str())) break;
            drain_quiet_announcements(/*room_is_quiet=*/!vad_in_speech);
        } else if (ev_type == "task.progress") {
            std::string tid, text;
            double pct = -1.0;
            bool force_speak = false;
            (void) json_get_string(payload, "task_id", tid);
            (void) json_get_string(payload, "text", text);
            (void) json_get_number(payload, "pct", pct);
            (void) json_get_bool(payload, "force_speak", force_speak);
            bool spoken_queued = false;
            const bool ok = state.task_delegator.post_progress(
                tid, text, static_cast<int>(pct), force_speak, ServerState::now_ms(), &spoken_queued);
            if (!ok) {
                (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"unknown or non-running task_id\"}");
                continue;
            }
            std::ostringstream tf;
            tf << "\"task_id\":\"" << json_escape(tid)
               << "\",\"pct\":" << static_cast<int>(pct)
               << ",\"text\":\"" << json_escape(text)
               << "\",\"spoken_queued\":" << (spoken_queued ? "true" : "false");
            if (!send_event("task.progress", tf.str())) break;
            drain_quiet_announcements(/*room_is_quiet=*/!vad_in_speech);
        } else if (ev_type == "task.complete" || ev_type == "task.fail") {
            std::string tid, text, urgency = "normal";
            (void) json_get_string(payload, "task_id", tid);
            (void) json_get_string(payload, "text", text);
            (void) json_get_string(payload, "urgency", urgency);
            const bool is_fail = (ev_type == "task.fail");
            if (!state.task_delegator.complete_task(tid, text, urgency, ServerState::now_ms(), is_fail)) {
                (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"unknown task_id\"}");
                continue;
            }
            std::ostringstream tf;
            tf << "\"task_id\":\"" << json_escape(tid)
               << "\",\"status\":\"" << (is_fail ? "failed" : "completed")
               << "\",\"text\":\"" << json_escape(text) << "\"";
            if (!send_event(is_fail ? "task.failed" : "task.completed", tf.str())) break;
            drain_quiet_announcements(/*room_is_quiet=*/!vad_in_speech);
        } else if (ev_type == "task.cancel") {
            std::string tid;
            (void) json_get_string(payload, "task_id", tid);
            const bool ok = state.task_delegator.cancel_task(tid, ServerState::now_ms());
            if (!send_event("task.cancelled", "\"task_id\":\"" + json_escape(tid) + "\",\"cancelled\":" + (ok ? "true" : "false"))) break;
        } else if (ev_type == "task.list") {
            if (!send_event("task.list", serialize_delegated_tasks_json())) break;
        } else {
            (void) send_event("error", "\"error\":{\"type\":\"invalid_request_error\",\"message\":\"unsupported event type: " + json_escape(ev_type) + "\"}");
        }
    }

    join_or_cancel_response(/*do_cancel=*/true, /*emit_cancelled_ev=*/false);
    release_stt_stream();
    close_socket(fd);
    std::fprintf(stderr, "[WS] /v1/realtime closed (%s)\n", session_id.c_str());
}

void handle_http_client(SocketHandle fd, ServerState & state) {
    // Read HTTP request header (bounded 30 s deadline so stalled HTTP clients cannot leak threads)
    std::string raw;
    raw.reserve(4096);
    char buf[2048];
    size_t hdr_end = std::string::npos;
    const int64_t http_hdr_deadline = ServerState::now_ms() + 30000;
    while (raw.size() < 65536) {
        const auto r = ::recv(fd, buf, sizeof(buf), 0);
        if (r < 0 && is_recv_retryable()) {
            if (g_stop.load() || ServerState::now_ms() >= http_hdr_deadline) { close_socket(fd); return; }
            continue;
        }
        if (r <= 0) { close_socket(fd); return; }
        raw.append(buf, static_cast<size_t>(r));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
    }
    if (hdr_end == std::string::npos) { close_socket(fd); return; }

    const std::string header = raw.substr(0, hdr_end);
    std::string body = raw.substr(hdr_end + 4);

    // Parse request line
    const size_t first_eol = header.find("\r\n");
    const std::string req_line = header.substr(0, first_eol);
    std::istringstream rl(req_line);
    std::string method, raw_path;
    rl >> method >> raw_path;
    std::string path = raw_path;
    std::string query;
    if (const size_t qpos = raw_path.find('?'); qpos != std::string::npos) {
        path  = raw_path.substr(0, qpos);
        query = raw_path.substr(qpos + 1);
    }

    // Parse Content-Length, Content-Type, Accept, Upgrade, Sec-WebSocket-Key, Authorization, X-Voice-Session
    size_t content_length = 0;
    std::string content_type;
    std::string accept_hdr;
    std::string upgrade_hdr;
    std::string ws_key_hdr;
    std::string auth_hdr;
    std::string voice_session_hdr;
    {
        std::istringstream hs(header);
        std::string hline;
        std::getline(hs, hline);
        while (std::getline(hs, hline)) {
            if (!hline.empty() && hline.back() == '\r') hline.pop_back();
            std::string low = hline;
            for (char & c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (low.rfind("content-length:", 0) == 0) {
                content_length = static_cast<size_t>(std::stoull(hline.substr(15)));
            } else if (low.rfind("content-type:", 0) == 0) {
                content_type = hline.substr(13);
            } else if (low.rfind("accept:", 0) == 0) {
                accept_hdr = hline.substr(7);
            } else if (low.rfind("upgrade:", 0) == 0) {
                upgrade_hdr = low.substr(8);
            } else if (low.rfind("sec-websocket-key:", 0) == 0) {
                ws_key_hdr = hline.substr(18);
            } else if (low.rfind("authorization:", 0) == 0) {
                auth_hdr = hline.substr(14);
            } else if (low.rfind("x-voice-session:", 0) == 0) {
                voice_session_hdr = hline.substr(16);
            }
        }
    }

    // Optional constant-time Bearer auth (--api-key-file / VOICE_API_KEY)
    if (!state.api_key.empty() && !llama_voice::verify_bearer_authorization(auth_hdr, state.api_key)) {
        const std::string e = "{\"error\":\"unauthorized\"}";
        send_http_response(fd, 401, "Unauthorized", "application/json", e.data(), e.size(),
                           "WWW-Authenticate: Bearer\r\n");
        close_socket(fd);
        return;
    }

    // OpenAI Realtime WebSocket upgrade (GET /v1/realtime)
    if (method == "GET" && path == "/v1/realtime") {
        if (upgrade_hdr.find("websocket") != std::string::npos && !ws_key_hdr.empty()) {
            handle_realtime_websocket(fd, state, ws_key_hdr, query, body);
            return;
        }
        const std::string e = "{\"error\":{\"message\":\"Expected WebSocket Upgrade header on /v1/realtime\"}}";
        send_http_response(fd, 426, "Upgrade Required", "application/json", e.data(), e.size());
        close_socket(fd);
        return;
    }
    const int64_t http_body_deadline = ServerState::now_ms() + 60000;
    const size_t  http_body_limit    = (path == "/v1/batches/transcriptions") ? (128u * 1024u * 1024u) : (32u * 1024u * 1024u);
    while (body.size() < content_length && body.size() < http_body_limit) {
        const auto r = ::recv(fd, buf, sizeof(buf), 0);
        if (r < 0 && is_recv_retryable()) {
            if (g_stop.load() || ServerState::now_ms() >= http_body_deadline) break;
            continue;
        }
        if (r <= 0) break;
        body.append(buf, static_cast<size_t>(r));
    }

    if (method == "GET" && (path == "/" || path == "/ui" || path == "/index.html")) {
        const std::string & html = llama_voice::embedded_web_ui_html();
        send_http_response(fd, 200, "OK", "text/html; charset=utf-8", html.data(), html.size(),
                           "Cache-Control: no-cache\r\n");
        close_socket(fd);
        return;
    }

    if (method == "GET" && (path == "/health" || path == "/v1/audio/voices")) {
        const std::string bname = !state.gpu_backend_name.empty()
            ? state.gpu_backend_name
            : ((state.has_kale() || state.has_wake() || state.dpdfnet.is_loaded()) ? "CPU" : "none");
        const uint32_t srate = state.has_tts() ? 24000 : 16000;
        const bool has_any_gpu_cfg = state.has_reverb() || state.has_kokoro() || state.has_stt() ||
                                     (state.has_isolator() && !state.isolator_is_dpdfnet) ||
                                     state.has_omni() || state.has_speaker_id();
        const bool gpu_sleeping = has_any_gpu_cfg && !state.any_gpu_loaded();
        std::ostringstream js;
        js << "{\"status\":\"ok\",\"backend\":\"" << json_escape(bname)
           << "\",\"gpu_sleeping\":" << (gpu_sleeping ? "true" : "false")
           << ",\"tts_enabled\":" << (state.has_tts() ? "true" : "false")
           << ",\"reverb_enabled\":" << (state.has_reverb() ? "true" : "false")
           << ",\"omnivoice_enabled\":" << (state.has_omnivoice() ? "true" : "false")
           << ",\"omnivoice_loaded\":" << (state.omnivoice.is_loaded() ? "true" : "false")
           << ",\"lazy_whisper_enabled\":" << (state.has_lazy_whisper() ? "true" : "false")
           << ",\"lazy_whisper_loaded\":" << (state.lazy_whisper_stt.is_loaded() ? "true" : "false")
           << ",\"clone_enabled\":" << (state.has_clone() ? "true" : "false")
           << ",\"kale_enabled\":" << (state.has_kale() ? "true" : "false")
           << ",\"kokoro_enabled\":" << (state.has_kokoro() ? "true" : "false")
           << ",\"stt_enabled\":" << (state.has_stt() ? "true" : "false")
           << ",\"omni_enabled\":" << (state.has_omni() ? "true" : "false")
           << ",\"speaker_id_enabled\":" << (state.has_speaker_id() ? "true" : "false")
           << ",\"vad_enabled\":" << (state.has_vad() ? "true" : "false")
           << ",\"denoise_enabled\":" << (state.has_isolator() ? "true" : "false")
           << ",\"audio_filter_adaptive\":" << (state.audio_filter_adaptive ? "true" : "false")
           << ",\"audio_filter_natural\":" << (state.audio_filter_natural.enabled ? "true" : "false")
           << ",\"stt_engine\":\"" << (state.has_stt() ? (state.stt_is_cohere ? "cohere_asr_v2" : (state.stt_is_whisper ? "whisper" : "moonshine")) : "none") << "\""
           << ",\"stt_backend\":\"" << (state.has_stt() ? (state.use_gpu_for_stt() ? "gpu" : "cpu") : "none") << "\""
           << ",\"speaker_id_backend\":\"" << (state.has_speaker_id() ? (state.use_gpu_for_speaker_id() ? "gpu" : "cpu") : "none") << "\""
           << ",\"tts_backend\":\"" << (state.has_tts() ? (state.use_gpu_for_tts() ? "gpu" : "cpu") : "none") << "\""
           << ",\"cpu_affinity\":\"" << json_escape(state.cpu_affinity_spec) << "\""
           << ",\"wake_prewarm_enabled\":" << (state.wake_prewarm_url.empty() ? "false" : "true")
           << ",\"wake_prewarm_checks\":" << state.wake_prewarm_checks.load()
           << ",\"wake_prewarm_wakes\":" << state.wake_prewarm_wakes.load()
           << ",\"gpu_keepalive_enabled\":" << (state.gpu_keepalive_enabled ? "true" : "false")
           << ",\"gpu_keepalive_pulses\":" << state.gpu_keepalive_pulses.load()
           << ",\"stt_beam_size\":" << state.stt_decode_opts.beam_size
           << ",\"stt_hotwords\":" << state.stt_hotword_count()
           << ",\"vad_threshold\":" << state.vad_threshold
           << ",\"wyoming_server_vad\":" << (state.wyoming_server_vad_active() ? "true" : "false")
           << ",\"wyoming_vad_silence_ms\":" << state.wyoming_vad_silence_ms
           << ",\"wyoming_vad_timeout_s\":" << state.wyoming_vad_timeout_s
           << ",\"wyoming_smart_eos\":" << (state.wyoming_smart_eos_active() ? "true" : "false")
           << ",\"wyoming_smart_eos_ms\":" << state.wyoming_smart_eos_ms
           << ",\"wake_enabled\":" << (state.has_wake() ? "true" : "false")
           << ",\"wake_verify_strong\":" << (state.wake_verify_strong ? "true" : "false")
           << ",\"wake_vad_spotter\":" << (state.wake_vad_spotter ? "true" : "false")
           << ",\"aec_enabled\":" << (state.aec_enabled ? "true" : "false")
           << ",\"beamform_enabled\":" << (state.beamform_enabled ? "true" : "false")
           << ",\"dereverb_enabled\":" << (state.dereverb_enabled ? "true" : "false")
           << ",\"followup_s\":" << state.wake_followup_s
           << ",\"followup_triggers\":" << state.followup_triggers.load()
           << ",\"followup_chatter_drops\":" << state.followup_chatter_drops.load()
           << ",\"llm_bridge_enabled\":" << (state.has_llm() ? "true" : "false")
           << ",\"llm_reasoning_mode\":\"" << json_escape(state.llm_cfg.reasoning_mode.empty() ? "server" : state.llm_cfg.reasoning_mode) << "\""
           << ",\"llm_bridge_ack\":" << (state.llm_bridge_ack ? "true" : "false")
           << ",\"speculative_prefill\":" << (state.speculative_prefill ? "true" : "false")
           << ",\"speculative_prefills_fired\":" << state.speculative_prefills_fired.load()
           << ",\"cohere_alignatt\":" << ((state.stt_is_cohere && state.cohere_alignatt) ? "true" : "false")
           << ",\"stt_stream_latency\":\"" << llama_voice::cohere_stream_latency_name(state.cohere_stream_latency) << "\""
           << ",\"thinking_bridges_spoken\":" << state.thinking_bridges_spoken.load()
           << ",\"proactive_queue_depth\":" << state.proactive_depth()
           << ",\"proactive_turns_spoken\":" << state.proactive_turns_spoken.load()
           << ",\"active_delegated_tasks\":" << state.task_delegator.active_count()
           << ",\"delegated_tasks_spoken\":" << state.delegated_tasks_spoken.load()
           << ",\"srota_turn_enabled\":" << (state.has_srota_turn() ? "true" : "false")
           << ",\"srota_turn_backend\":\"" << (state.has_srota_turn() ? state.srota_turn.backend_name() : "none") << "\""
           << ",\"diarizer_enabled\":" << (state.has_diarizer() ? "true" : "false")
           << ",\"diarizer_backend\":\"" << (state.has_diarizer() ? state.diarizer.backend_name() : "none") << "\""
           << ",\"diarizer_last_active_speakers\":" << state.last_diar_active_speakers.load()
           << ",\"diarizer_last_overlap_ratio\":" << state.last_diar_overlap_ratio.load()
           << ",\"voxlock_enabled\":" << (state.has_voxlock() ? "true" : "false")
           << ",\"voxlock_backend\":\"" << (state.has_voxlock() ? state.voxlock.backend_name() : "none") << "\""
           << ",\"voxlock_enrolled\":" << state.voxlock_enrollments.size()
           << ",\"wake_voxlock_mode\":\"" << json_escape(state.wake_voxlock_mode) << "\""
           << ",\"wake_voxlock_runs\":" << state.wake_voxlock_runs.load()
           << ",\"wake_voxlock_wins\":" << state.wake_voxlock_wins.load()
           << ",\"restorer_enabled\":" << (state.has_restorer() ? "true" : "false")
           << ",\"restorer_backend\":\"" << (state.has_restorer() ? state.restorer.backend_name() : "none") << "\""
           << ",\"overtone_enabled\":" << (state.has_overtone() ? "true" : "false")
           << ",\"overtone_loaded\":" << (state.overtone.is_loaded() ? "true" : "false")
           << ",\"overtone_lazy\":" << (state.overtone_lazy ? "true" : "false")
           << ",\"overtone_backend\":\"" << (state.overtone.is_loaded() ? state.overtone.backend_name() : (state.has_overtone() ? "lazy" : "none")) << "\""
           << ",\"tts_overtone_enabled\":" << ((state.tts_overtone_enabled && state.has_overtone()) ? "true" : "false")
           << ",\"ap_bwe_enabled\":" << (state.has_ap_bwe() ? "true" : "false")
           << ",\"ap_bwe_loaded\":" << (state.ap_bwe.is_loaded() ? "true" : "false")
           << ",\"ap_bwe_lazy\":" << (state.ap_bwe_lazy ? "true" : "false")
           << ",\"ap_bwe_backend\":\"" << (state.ap_bwe.is_loaded() ? state.ap_bwe.backend_name() : (state.has_ap_bwe() ? "lazy" : "none")) << "\""
           << ",\"tts_ap_bwe_enabled\":" << ((state.tts_ap_bwe_enabled && state.has_ap_bwe()) ? "true" : "false")
           << ",\"tts_restore_enabled\":" << ((state.tts_restore_enabled && state.has_restorer()) ? "true" : "false")
           << ",\"tts_restore_48k\":" << (state.tts_restore_48k ? "true" : "false")
           << ",\"reverb_lazy\":" << (state.reverb_lazy ? "true" : "false")
           << ",\"reverb_loaded\":" << (state.pipeline.is_model_loaded() ? "true" : "false")
           << ",\"restorer_cutoff_hz\":" << state.restorer_cutoff_hz
           << ",\"tts_restorer_cutoff_hz\":" << state.tts_restorer_cutoff_hz
           << ",\"omni_voices\":" << (state.omni_voices_all ? "\"all\"" : ([&]() {
                std::string s = "[";
                for (size_t i = 0; i < state.omni_voices_list.size(); ++i) {
                    if (i) s += ",";
                    s += "\"" + json_escape(state.omni_voices_list[i]) + "\"";
                }
                s += "]";
                return s;
            }()))
           << ",\"npu\":" << state.npu.health_json()
           << ",\"realtime_ws\":true,\"webrtc_signaling\":true,\"batch_transcriptions\":true,\"mcp_endpoint\":true"
           << ",\"sample_rate\":" << srate
           << ",\"default_voice\":\"" << json_escape(state.get_default_voice())
           << "\",\"rss_mb\":" << cur_rss_mb()
           << ",\"peak_rss_mb\":" << max_rss_mb()
           << ",\"gpu_scratch_mb\":" << state.shared_gpu_scratch_mb()
           << ",\"kokoro_lazy\":" << (state.kokoro_lazy ? "true" : "false")
           << ",\"qwen3_tts_enabled\":" << (state.has_qwen3_tts() ? "true" : "false")
           << ",\"qwen3_tts_loaded\":" << (state.qwen3_tts.is_loaded() ? "true" : "false")
           << ",\"qwen3_tts_lazy\":" << (state.qwen3_tts_lazy ? "true" : "false")
           << ",\"qwen3_tts_backend\":\"" << (state.qwen3_tts.is_loaded() ? state.qwen3_tts.backend_name() : (state.has_qwen3_tts() ? "lazy" : "none")) << "\""
           << ",\"breeze_tts_enabled\":" << (state.has_breeze_tts() ? "true" : "false")
           << ",\"breeze_tts_loaded\":" << (state.breeze_tts.is_loaded() ? "true" : "false")
           << ",\"breeze_tts_lazy\":" << (state.breeze_tts_lazy ? "true" : "false")
           << ",\"breeze_tts_backend\":\"" << (state.breeze_tts.is_loaded() ? state.breeze_tts.backend_name() : (state.has_breeze_tts() ? "lazy" : "none")) << "\""
           << ",\"breeze_actor_auto\":" << (state.breeze_actor_auto ? "true" : "false")
           << ",\"qwen3_actor_auto\":" << (state.qwen3_actor_auto ? "true" : "false")
           << ",\"breeze_voices\":" << (state.breeze_voices_all ? "\"all\"" : ([&]() {
                std::string s = "[";
                for (size_t i = 0; i < state.breeze_voices_list.size(); ++i) {
                    if (i) s += ",";
                    s += "\"" + json_escape(state.breeze_voices_list[i]) + "\"";
                }
                s += "]";
                return s;
            }()))
           << ",\"wake_custom_phrases\":" << ([&]() {
                std::string s = "[";
                for (size_t i = 0; i < state.wake_custom_phrases.size(); ++i) {
                    if (i) s += ",";
                    s += "\"" + json_escape(llama_voice::BreezeActorRouter::trim(state.wake_custom_phrases[i])) + "\"";
                }
                s += "]";
                return s;
            }())
           << ",\"wake_recent_turns\":" << state.wake_asr_log.size()
           << ",\"pronunciation_rules\":" << llama_voice::PronunciationLexicon::global().size()
           << ",\"speaker_auto_adapt\":" << (state.speaker_auto_adapt ? "true" : "false")
           << ",\"speaker_auto_guest\":" << (state.speaker_auto_guest ? "true" : "false")
           << ",\"speaker_memory_enabled\":" << (!state.speaker_memory.storage_dir().empty() || state.has_speaker_id() ? "true" : "false")
           << ",\"speaker_guests\":" << state.speaker_id.guests().size()
           << ",\"enrolled_speakers\":[";
        {
            std::lock_guard<std::mutex> mlk(state.meta_mu);
            bool sf = true;
            for (const auto & p : state.speakers_meta) {
                if (!sf) js << ",";
                sf = false;
                js << "{\"name\":\"" << json_escape(p.name) << "\",\"samples\":" << p.samples
                   << ",\"adapted_samples\":" << p.adapted_samples
                   << ",\"consistency\":" << p.mean_intra_cos;
                if (!p.card.empty()) {
                    js << ",\"card\":" << ServerState::speaker_card_to_json(p.card);
                }
                js << "}";
            }
        }
        js << "],\"loaded_engines\":[";
        {
            bool lf = true;
            auto add_le = [&](const char * nm) { if (!lf) js << ","; lf = false; js << "\"" << nm << "\""; };
            if (state.pipeline.is_model_loaded()) add_le("reverb");
            if (state.pipeline.is_dac_loaded()) add_le("higgs_dac");
            if (state.omnivoice.is_loaded()) add_le("omnivoice");
            if (state.kale.is_loaded()) add_le("kale");
            if (state.kokoro.is_loaded()) add_le("kokoro");
            if (state.qwen3_tts.is_loaded()) add_le("qwen3_tts");
            if (state.breeze_tts.is_loaded()) add_le("breeze_tts");
            if (state.stt.is_loaded()) add_le("moonshine");
            if (state.whisper_stt.is_loaded()) add_le("whisper");
            if (state.cohere_stt.is_loaded()) add_le("cohere_asr_v2");
            if (state.voice_isolator.is_loaded()) add_le("voice_isolator");
            if (state.dpdfnet.is_loaded()) add_le("dpdfnet");
        if (state.aec_enabled) add_le("aec");
            if (state.speaker_id.is_loaded()) add_le("speaker_id");
            if (state.omni.is_loaded()) add_le("omni");
            if (state.wake.is_loaded()) add_le("wake");
            if (state.vad.is_loaded()) add_le("silero_vad");
            if (state.restorer.is_loaded()) add_le("restorer");
            if (state.overtone.is_loaded()) add_le("overtone");
            if (state.ap_bwe.is_loaded()) add_le("ap_bwe");
            if (state.srota_turn.is_loaded()) add_le("srota_turn");
            if (state.diarizer.is_loaded()) add_le("nemotron_diarizer");
            if (state.voxlock.is_loaded()) add_le("voxlock");
        }
        bool first = true;
        {
            std::lock_guard<std::mutex> mlk(state.meta_mu);
            js << "],\"voice_moods\":" << state.voice_moods_json_meta
               << ",\"voice_cues\":" << state.voice_cues_json_meta
               << ",\"voices\":[";
            for (const auto & [k, v] : state.voices_meta) {
                if (llama_voice::VoiceDirectives::is_mood_subprofile_name(k)) continue;
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(k) << "\",\"engine\":\"reverb-tts\",\"language\":\"" << json_escape(v.language)
                   << "\",\"steps\":" << v.steps
                   << ",\"studio_fx\":" << (v.studio_fx ? "true" : "false") << "}";
            }
        }
        if (state.has_kale() && state.kale.is_loaded()) {
            for (const auto & kv : state.kale.voices()) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(kv.name) << "\",\"engine\":\"kale-nano\",\"language\":\"" << json_escape(kv.accent)
                   << "\",\"description\":\"" << json_escape(kv.description) << "\"}";
            }
        }
        if (state.has_kokoro() && !state.kokoro_voices_cache.empty()) {
            for (const auto & kv : state.kokoro_voices_cache) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(kv.id) << "\",\"engine\":\"kokoro-82m\",\"language\":\"" << json_escape(kv.language) << "\"}";
            }
        }
        if (state.has_qwen3_tts() && !state.qwen3_tts_speakers_cache.empty()) {
            for (const auto & spk : state.qwen3_tts_speakers_cache) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"qwen:" << json_escape(spk) << "\",\"engine\":\"qwen3-tts-12hz\",\"language\":\"multilingual\"}";
            }
        }
        if (state.has_breeze_tts()) {
            if (!first) js << ",";
            first = false;
            js << "{\"name\":\"breeze:S0\",\"engine\":\"breeze-tts-2\",\"language\":\"en\"}";
        }
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    // Omarchy voice-lite drop-in readiness & capability inventory: GET /props
    if (method == "GET" && path == "/props") {
        const std::string bname = !state.gpu_backend_name.empty()
            ? state.gpu_backend_name
            : ((state.has_kale() || state.has_wake() || state.dpdfnet.is_loaded() || state.has_vad()) ? "CPU" : "none");
        std::ostringstream js;
        js << "{\"models\":{\"stt\":[";
        {
            bool sf = true;
            auto add_s = [&](const char * nm) { if (!sf) js << ","; sf = false; js << "\"" << nm << "\""; };
            if (state.has_stt()) add_s(state.stt_is_cohere ? "cohere-transcribe-2.0" : (state.stt_is_whisper ? "whisper-stt" : "moonshine-stt"));
            if (state.has_lazy_whisper()) add_s("whisper-large-v3-turbo");
        }
        js << "],\"tts\":[";
        {
            bool tf = true;
            auto add_t = [&](const char * nm) { if (!tf) js << ","; tf = false; js << "\"" << nm << "\""; };
            if (state.has_kokoro())    add_t("kokoro-82m");
            if (state.has_qwen3_tts()) add_t("qwen3-tts-12hz");
            if (state.has_breeze_tts()) add_t("breeze-tts-2");
            if (state.has_reverb())    add_t("reverb-tts");
            if (state.has_omnivoice()) add_t("omnivoice");
            if (state.has_kale())      add_t("kale-nano");
        }
        js << "],\"vad\":[";
        if (state.has_vad()) js << "\"silero-vad-v5\"";
        js << "],\"turn\":[";
        if (state.has_srota_turn()) js << "\"srota-turn\"";
        else if (state.has_vad())   js << "\"silero-vad-turn\"";
        js << "]},\"backend\":\"llama-voice.cpp\""
           << ",\"device\":\"" << json_escape(bname) << "\""
           << ",\"alias\":\"" << json_escape(state.server_alias) << "\""
           << ",\"sample_rate\":" << (state.has_tts() ? 24000 : 16000)
           << ",\"stt_sample_rate\":16000"
           << ",\"voice_presets\":[\"woman\",\"man\"]"
           << ",\"voices\":[";
        {
            bool vf = true;
            auto add_v = [&](const std::string & nm) {
                if (!vf) js << ",";
                vf = false;
                js << "\"" << json_escape(nm) << "\"";
            };
            if (state.has_kokoro()) {
                for (const auto & kv : state.kokoro_voices_cache) add_v(kv.id);
            }
            if (state.has_qwen3_tts()) {
                for (const auto & spk : state.qwen3_tts_speakers_cache) add_v("qwen:" + spk);
            }
            if (state.has_breeze_tts()) add_v("breeze:S0");
            {
                std::lock_guard<std::mutex> mlk(state.meta_mu);
                for (const auto & [k, _] : state.voices_meta) {
                    if (!llama_voice::VoiceDirectives::is_mood_subprofile_name(k)) add_v(k);
                }
            }
            if (state.has_kale() && state.kale.is_loaded()) {
                for (const auto & kv : state.kale.voices()) add_v(kv.name);
            }
        }
        js << "],\"threads\":" << state.server_threads
           << ",\"load_seconds\":" << state.load_seconds << "}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        std::ostringstream js;
        js << "{\"object\":\"list\",\"data\":[";
        bool first = true;
        auto add_m = [&](const char * id) {
            if (!first) js << ",";
            first = false;
            js << "{\"id\":\"" << id << "\",\"object\":\"model\",\"owned_by\":\"llama-voice.cpp\"}";
        };
        if (state.has_reverb()) add_m("reverb-tts");
        if (state.has_kale())   add_m("kale-nano");
        if (state.has_kokoro())    add_m("kokoro-82m");
        if (state.has_qwen3_tts()) add_m("qwen3-tts-12hz");
        if (state.has_breeze_tts()) add_m("breeze-tts-2");
        if (state.has_stt())    add_m(state.stt_is_cohere ? "cohere-transcribe-2.0" : (state.stt_is_whisper ? "whisper-stt" : "moonshine-stt"));
        if (state.has_omni())       add_m("lfm3-omni-audio");
        if (state.has_speaker_id()) add_m("wespeaker-resnet34");
        if (state.has_wake())       add_m("openwakeword");
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    auto url_decode = [](const std::string & in) -> std::string {
        std::string out;
        out.reserve(in.size());
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < in.size(); ++i) {
            if (in[i] == '+') {
                out.push_back(' ');
            } else if (in[i] == '%' && i + 2 < in.size()) {
                const int h1 = hex(in[i + 1]), h2 = hex(in[i + 2]);
                if (h1 >= 0 && h2 >= 0) {
                    out.push_back(static_cast<char>((h1 << 4) | h2));
                    i += 2;
                } else {
                    out.push_back(in[i]);
                }
            } else {
                out.push_back(in[i]);
            }
        }
        return out;
    };
    auto get_query_param = [&](const std::string & key) -> std::string {
        const std::string qk = key + "=";
        size_t pos = 0;
        while (pos < query.size()) {
            size_t amp = query.find('&', pos);
            if (amp == std::string::npos) amp = query.size();
            if (amp - pos >= qk.size() && query.compare(pos, qk.size(), qk) == 0) {
                return url_decode(query.substr(pos + qk.size(), amp - (pos + qk.size())));
            }
            pos = amp + 1;
        }
        return {};
    };

    // Guided Voice Enrollment & Speaker Biometric Profile Management API
    if (method == "GET" && path == "/v1/audio/speakers") {
        const auto prompts = llama_voice::SpeakerIdModel::guided_enrollment_prompts();
        std::ostringstream js;
        js << "{\"speaker_id_enabled\":" << (state.has_speaker_id() ? "true" : "false")
           << ",\"vad_enabled\":" << (state.has_vad() ? "true" : "false")
           << ",\"denoise_enabled\":" << (state.has_isolator() ? "true" : "false")
           << ",\"persistent\":" << (!state.speaker_dir.empty() ? "true" : "false")
           << ",\"auto_adapt\":" << (state.speaker_auto_adapt ? "true" : "false")
           << ",\"auto_guest\":" << (state.speaker_auto_guest ? "true" : "false")
           << ",\"memory_persistent\":" << (!state.speaker_memory.storage_dir().empty() ? "true" : "false")
           << ",\"guest_count\":" << state.speaker_id.guests().size()
           << ",\"prompts\":[";
        for (size_t i = 0; i < prompts.size(); ++i) {
            if (i) js << ",";
            js << "{\"step\":" << prompts[i].step
               << ",\"title\":\"" << json_escape(prompts[i].title) << "\""
               << ",\"style\":\"" << json_escape(prompts[i].style) << "\""
               << ",\"text\":\"" << json_escape(prompts[i].text) << "\"}";
        }
        js << "],\"speakers\":[";
        {
            std::lock_guard<std::mutex> mlk(state.meta_mu);
            for (size_t i = 0; i < state.speakers_meta.size(); ++i) {
                const auto & p = state.speakers_meta[i];
                if (i) js << ",";
                js << "{\"name\":\"" << json_escape(p.name) << "\""
                   << ",\"samples\":" << p.samples
                   << ",\"adapted_samples\":" << p.adapted_samples
                   << ",\"mean_consistency\":" << p.mean_intra_cos
                   << ",\"min_consistency\":" << p.min_intra_cos
                   << ",\"threshold\":" << p.threshold
                   << ",\"card\":" << ServerState::speaker_card_to_json(p.card) << "}";
            }
        }
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "DELETE" && path == "/v1/audio/speakers") {
        const std::string name = get_query_param("name");
        if (name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?name=<speaker> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const bool removed = state.remove_speaker_locked(name);
        const std::string s = "{\"removed\":" + std::string(removed ? "true" : "false") +
                              ",\"name\":\"" + json_escape(name) + "\"}";
        send_http_response(fd, removed ? 200 : 404, removed ? "OK" : "Not Found", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] DELETE /v1/audio/speakers name=%s removed=%d\n", name.c_str(), removed ? 1 : 0);
        close_socket(fd);
        return;
    }

    // Speaker Person Cards: GET/POST/PUT /v1/audio/speakers/card
    if (method == "GET" && path == "/v1/audio/speakers/card") {
        const std::string name = get_query_param("name");
        if (name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?name=<speaker> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SpeakerPersonCard card;
        bool found = false;
        {
            std::lock_guard<std::mutex> mlk(state.meta_mu);
            for (const auto & p : state.speakers_meta) {
                if (p.name == name) {
                    card  = p.card;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            const std::string e = "{\"error\":{\"message\":\"speaker not found\"}}";
            send_http_response(fd, 404, "Not Found", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string s = "{\"name\":\"" + json_escape(name) + "\",\"card\":" + ServerState::speaker_card_to_json(card) + "}";
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if ((method == "POST" || method == "PUT") && path == "/v1/audio/speakers/card") {
        std::string name;
        if (!json_get_string(body, "name", name) || name.empty()) {
            name = get_query_param("name");
        }
        if (name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing speaker name\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SpeakerPersonCard card;
        {
            std::lock_guard<std::mutex> lk(state.speaker_id_mutex());
            (void) state.speaker_id.get_person_card(name, card);
        }
        std::string v;
        if (json_get_string(body, "display_name", v))       card.display_name       = v;
        if (json_get_string(body, "relationship", v))       card.relationship       = v;
        if (json_get_string(body, "notes", v))              card.notes              = v;
        if (json_get_string(body, "preferred_voice", v))    card.preferred_voice    = v;
        if (json_get_string(body, "preferred_language", v)) card.preferred_language = v;
        std::string serr;
        const bool ok = state.set_speaker_card_locked(name, card, &serr);
        if (!ok) {
            const std::string e = "{\"error\":{\"message\":\"speaker not found (enroll voice first)\"}}";
            send_http_response(fd, 404, "Not Found", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string s = "{\"updated\":true,\"name\":\"" + json_escape(name) +
                              "\",\"persisted\":" + (!state.speaker_dir.empty() ? "true" : "false") +
                              ",\"card\":" + ServerState::speaker_card_to_json(card) + "}";
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] %s /v1/audio/speakers/card name=%s role=%s\n",
                     method.c_str(), name.c_str(), card.relationship.c_str());
        close_socket(fd);
        return;
    }

    // Auto-Guest Discovery: GET/DELETE /v1/audio/speakers/guests
    if (method == "GET" && path == "/v1/audio/speakers/guests") {
        std::vector<llama_voice::GuestProfile> gsnap;
        {
            std::lock_guard<std::mutex> lk(state.speaker_id_mutex());
            gsnap = state.speaker_id.guests();
        }
        std::ostringstream js;
        js << "{\"auto_guest\":" << (state.speaker_auto_guest ? "true" : "false") << ",\"guests\":[";
        for (size_t i = 0; i < gsnap.size(); ++i) {
            const auto & g = gsnap[i];
            if (i) js << ",";
            js << "{\"id\":\"" << json_escape(g.id) << "\""
               << ",\"sample_count\":" << g.sample_count
               << ",\"exemplars\":" << g.exemplars.size()
               << ",\"first_seen_ms\":" << g.first_seen_ms
               << ",\"last_seen_ms\":" << g.last_seen_ms
               << ",\"last_room\":\"" << json_escape(g.last_room) << "\""
               << ",\"last_transcript\":\"" << json_escape(g.last_transcript) << "\"}";
        }
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "DELETE" && path == "/v1/audio/speakers/guests") {
        const std::string gid = get_query_param("id");
        if (gid.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?id=<guest_NNN> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const bool removed = state.remove_guest_locked(gid);
        const std::string s = "{\"removed\":" + std::string(removed ? "true" : "false") +
                              ",\"id\":\"" + json_escape(gid) + "\"}";
        send_http_response(fd, removed ? 200 : 404, removed ? "OK" : "Not Found", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    // Retroactive Guest Claim / Merge: POST /v1/audio/speakers/bind
    if (method == "POST" && path == "/v1/audio/speakers/bind") {
        std::string guest_id, target_name;
        (void) json_get_string(body, "guest_id", guest_id);
        if (guest_id.empty()) guest_id = get_query_param("guest_id");
        (void) json_get_string(body, "target", target_name);
        if (target_name.empty()) (void) json_get_string(body, "name", target_name);
        if (target_name.empty()) target_name = get_query_param("target");
        if (guest_id.empty() || target_name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"guest_id and target are required\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        bool merge_if_exists = true;
        (void) json_get_bool(body, "merge", merge_if_exists);
        llama_voice::SpeakerPersonCard card;
        bool has_card = false;
        std::string v;
        if (json_get_string(body, "display_name", v))       { card.display_name       = v; has_card = true; }
        if (json_get_string(body, "relationship", v))       { card.relationship       = v; has_card = true; }
        if (json_get_string(body, "notes", v))              { card.notes              = v; has_card = true; }
        if (json_get_string(body, "preferred_voice", v))    { card.preferred_voice    = v; has_card = true; }
        if (json_get_string(body, "preferred_language", v)) { card.preferred_language = v; has_card = true; }

        bool migrated_mem = false;
        std::string berr;
        const bool ok = state.bind_guest_locked(
            guest_id, target_name, has_card ? &card : nullptr, merge_if_exists, migrated_mem, &berr);
        if (!ok) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(berr.empty() ? "bind failed" : berr) + "\"}}";
            send_http_response(fd, 404, "Not Found", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string s = "{\"bound\":true,\"guest_id\":\"" + json_escape(guest_id) +
                              "\",\"target\":\"" + json_escape(target_name) +
                              "\",\"memory_migrated\":" + std::string(migrated_mem ? "true" : "false") +
                              ",\"persisted\":" + (!state.speaker_dir.empty() ? "true" : "false") + "}";
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] POST /v1/audio/speakers/bind %s -> %s (memory_migrated=%d)\n",
                     guest_id.c_str(), target_name.c_str(), migrated_mem ? 1 : 0);
        close_socket(fd);
        return;
    }

    // Ambiguity-Gated Local Per-Speaker Memory: GET/POST/DELETE /v1/audio/speakers/memory
    if (method == "GET" && path == "/v1/audio/speakers/memory") {
        const std::string spk = get_query_param("speaker");
        const std::string qtxt = get_query_param("q");
        if (spk.empty()) {
            const auto rows = state.speaker_memory.list_speakers();
            std::ostringstream js;
            js << "{\"persistent\":" << (!state.speaker_memory.storage_dir().empty() ? "true" : "false")
               << ",\"speakers\":[";
            for (size_t i = 0; i < rows.size(); ++i) {
                if (i) js << ",";
                js << "{\"speaker\":\"" << json_escape(rows[i].speaker) << "\""
                   << ",\"fact_count\":" << rows[i].fact_count
                   << ",\"episode_count\":" << rows[i].episode_count
                   << ",\"last_ts_ms\":" << rows[i].last_ts_ms << "}";
            }
            js << "]}";
            const std::string s = js.str();
            send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
            close_socket(fd);
            return;
        }
        const auto prof = state.speaker_memory.get_profile(spk);
        llama_voice::SpeakerPersonCard sc;
        const bool hc = state.get_speaker_card_cached(spk, sc);
        const std::string disp = (hc && !sc.display_name.empty()) ? sc.display_name : spk;
        const std::string ctx = state.speaker_memory.query_context(spk, disp, qtxt, 6, 4, 900);
        std::ostringstream js;
        js << "{\"speaker\":\"" << json_escape(spk) << "\""
           << ",\"persistent\":" << (!state.speaker_memory.storage_dir().empty() ? "true" : "false")
           << ",\"context_snippet\":\"" << json_escape(ctx) << "\""
           << ",\"facts\":[";
        for (size_t i = 0; i < prof.facts.size(); ++i) {
            const auto & f = prof.facts[i];
            if (i) js << ",";
            js << "{\"id\":\"" << json_escape(f.id) << "\""
               << ",\"category\":\"" << json_escape(f.category) << "\""
               << ",\"created_ms\":" << f.created_ms
               << ",\"source_score\":" << f.source_score
               << ",\"text\":\"" << json_escape(f.text) << "\"}";
        }
        js << "],\"episodes\":[";
        const size_t ep_beg = (prof.episodes.size() > 25) ? (prof.episodes.size() - 25) : 0;
        for (size_t i = ep_beg; i < prof.episodes.size(); ++i) {
            const auto & e = prof.episodes[i];
            if (i > ep_beg) js << ",";
            js << "{\"ts_ms\":" << e.ts_ms
               << ",\"room\":\"" << json_escape(e.room) << "\""
               << ",\"score\":" << e.score
               << ",\"text\":\"" << json_escape(e.text) << "\"}";
        }
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/speakers/memory") {
        std::string spk, text, kind = "fact", category = "general", room;
        (void) json_get_string(body, "speaker", spk);
        if (spk.empty()) spk = get_query_param("speaker");
        (void) json_get_string(body, "text", text);
        (void) json_get_string(body, "kind", kind);
        (void) json_get_string(body, "category", category);
        (void) json_get_string(body, "room", room);
        double score_d = 0.0, margin_d = 1.0, min_score_d = 0.42, min_margin_d = 0.08;
        bool has_score = json_get_number(body, "score", score_d);
        (void) json_get_number(body, "margin", margin_d);
        (void) json_get_number(body, "min_score", min_score_d);
        (void) json_get_number(body, "min_margin", min_margin_d);
        bool explicit_write = false;
        (void) json_get_bool(body, "explicit", explicit_write);
        if (!has_score && !explicit_write) {
            score_d = 0.0; // Force explicit=true OR verified score+margin so callers can never bypass ambiguity gate accidentally
        }
        llama_voice::SpeakerMemoryWriteGate gate;
        gate.speaker             = spk;
        gate.score               = static_cast<float>(score_d);
        gate.min_score           = static_cast<float>(min_score_d);
        gate.margin              = static_cast<float>(margin_d);
        gate.min_margin          = static_cast<float>(min_margin_d);
        gate.explicit_user_write = explicit_write;

        const auto wres = (to_lower_ascii(kind) == "episode")
            ? state.speaker_memory.record_episode(gate, text, room)
            : state.speaker_memory.add_fact(gate, text, category);
        std::ostringstream js;
        js << "{\"written\":" << (wres.written ? "true" : "false")
           << ",\"speaker\":\"" << json_escape(spk) << "\""
           << ",\"reason\":\"" << json_escape(wres.reason) << "\""
           << ",\"fact_id\":\"" << json_escape(wres.fact_id) << "\""
           << ",\"total_facts\":" << wres.total_facts
           << ",\"total_episodes\":" << wres.total_episodes << "}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "DELETE" && path == "/v1/audio/speakers/memory") {
        const std::string spk = get_query_param("speaker");
        const std::string fid = get_query_param("fact_id");
        if (spk.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?speaker=<name> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const bool removed = !fid.empty()
            ? state.speaker_memory.remove_fact(spk, fid)
            : state.speaker_memory.clear_speaker(spk);
        const std::string s = "{\"removed\":" + std::string(removed ? "true" : "false") +
                              ",\"speaker\":\"" + json_escape(spk) + "\"" +
                              (!fid.empty() ? ",\"fact_id\":\"" + json_escape(fid) + "\"" : "") + "}";
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    auto serialize_pronunciations_json = [&]() -> std::string {
        const auto rows = llama_voice::PronunciationLexicon::global().snapshot();
        std::ostringstream js;
        js << "{\"file\":\"" << json_escape(state.pronunciations_file)
           << "\",\"persisted\":" << (!state.pronunciations_file.empty() ? "true" : "false")
           << ",\"count\":" << rows.size() << ",\"rules\":[";
        for (size_t i = 0; i < rows.size(); ++i) {
            if (i) js << ",";
            js << "{\"word\":\"" << json_escape(rows[i].first)
               << "\",\"ipa\":\"" << json_escape(rows[i].second.ipa)
               << "\",\"say\":\"" << json_escape(rows[i].second.say)
               << "\",\"native\":\"" << json_escape(rows[i].second.native) << "\"}";
        }
        js << "]}";
        return js.str();
    };

    if (method == "GET" && path == "/v1/pronunciations") {
        state.refresh_pronunciations_locked(false);
        const std::string s = serialize_pronunciations_json();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/pronunciations") {
        std::string word, ipa, say, native_s, del_word;
        (void) json_get_string(body, "word", word);
        (void) json_get_string(body, "ipa", ipa);
        (void) json_get_string(body, "say", say);
        (void) json_get_string(body, "native", native_s);
        (void) json_get_string(body, "delete", del_word);
        word     = llama_voice::PronunciationLexicon::trim(word);
        ipa      = llama_voice::PronunciationLexicon::trim(ipa);
        say      = llama_voice::PronunciationLexicon::trim(say);
        native_s = llama_voice::PronunciationLexicon::trim(native_s);
        del_word = llama_voice::PronunciationLexicon::trim(del_word);
        if (!ipa.empty() && ipa.size() >= 3 && ipa.front() == '/' && ipa.back() == '/') {
            ipa = llama_voice::PronunciationLexicon::trim(ipa.substr(1, ipa.size() - 2));
        }
        if (del_word.empty() && (word.empty() || (ipa.empty() && say.empty() && native_s.empty()))) {
            const std::string e = "{\"error\":{\"message\":\"provide {word, ipa, say, native} (at least one) or {delete}\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        state.refresh_pronunciations_locked(false);
        {
            std::lock_guard<std::mutex> plk(state.pronunciations_mu);
            if (!del_word.empty()) {
                llama_voice::PronunciationLexicon::global().remove(del_word);
            } else {
                llama_voice::PronunciationLexicon::global().set(word, {ipa, say, native_s});
            }
            if (!state.pronunciations_file.empty()) {
                std::string serr;
                if (llama_voice::PronunciationLexicon::global().save_to_file(state.pronunciations_file, &serr)) {
                    std::error_code ec;
                    const auto mt = std::filesystem::last_write_time(state.pronunciations_file, ec);
                    if (!ec) { state.pronunciations_mtime = mt; state.pronunciations_has_mtime = true; }
                } else {
                    std::fprintf(stderr, "[TTS] Failed saving %s: %s\n", state.pronunciations_file.c_str(), serr.c_str());
                }
            }
        }
        const std::string s = serialize_pronunciations_json();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "DELETE" && path == "/v1/pronunciations") {
        const std::string word = llama_voice::PronunciationLexicon::trim(get_query_param("word"));
        if (word.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?word=<entry> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        bool removed = false;
        state.refresh_pronunciations_locked(false);
        {
            std::lock_guard<std::mutex> plk(state.pronunciations_mu);
            removed = llama_voice::PronunciationLexicon::global().remove(word);
            if (removed && !state.pronunciations_file.empty()) {
                std::string serr;
                if (llama_voice::PronunciationLexicon::global().save_to_file(state.pronunciations_file, &serr)) {
                    std::error_code ec;
                    const auto mt = std::filesystem::last_write_time(state.pronunciations_file, ec);
                    if (!ec) { state.pronunciations_mtime = mt; state.pronunciations_has_mtime = true; }
                }
            }
        }
        const std::string s = serialize_pronunciations_json();
        send_http_response(fd, removed ? 200 : 404, removed ? "OK" : "Not Found", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    // Engine #16 (Srota-Turn): POST /v1/turn/analyze
    // Accepts JSON {"sample_rate":16000,"user_pcm16_b64":"...","agent_pcm16_b64":"...","va_hint":false}
    if (method == "POST" && path == "/v1/turn/analyze") {
        if (!state.has_srota_turn()) {
            const std::string e = "{\"error\":{\"message\":\"Srota-Turn not loaded (pass --srota-turn <srota-turn.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string u_b64, a_b64;
        if (!json_get_string(body, "user_pcm16_b64", u_b64) || u_b64.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing user_pcm16_b64\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        (void) json_get_string(body, "agent_pcm16_b64", a_b64);
        auto decode_pcm16_f32 = [](const std::string & b64) -> std::vector<float> {
            if (b64.empty()) return {};
            auto raw = llama_voice::ws::base64_decode(b64);
            const size_t n = raw.size() / 2u;
            std::vector<float> out(n);
            const auto * s16 = reinterpret_cast<const int16_t *>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(s16[i]) / 32768.0f;
            return out;
        };
        auto u_pcm = decode_pcm16_f32(u_b64);
        auto a_pcm = decode_pcm16_f32(a_b64);
        bool use_hint = false;
        (void) json_get_bool(body, "va_hint", use_hint);
        llama_voice::SrotaTurnResult tr;
        {
            std::lock_guard<std::mutex> lk(state.use_gpu_for_srota_turn() ? state.synth_mu : state.srota_turn_mu);
            if (use_hint) {
                const size_t n50 = u_pcm.size() / 320u;
                std::vector<float> va(n50, 0.0f);
                for (size_t k = 0; k < n50 && (k + 1) * 320u <= a_pcm.size(); ++k) {
                    double s2 = 0.0;
                    for (size_t i = 0; i < 320u; ++i) s2 += static_cast<double>(a_pcm[k * 320u + i]) * a_pcm[k * 320u + i];
                    if (std::sqrt(s2 / 320.0) > 0.015) va[k] = 1.0f;
                }
                tr = state.srota_turn.infer_with_agent_va(u_pcm, va);
            } else {
                tr = state.srota_turn.infer_stereo(u_pcm, a_pcm);
            }
        }
        std::ostringstream js;
        js << "{\"n_frames\":" << tr.n_frames
           << ",\"fps\":" << tr.fps
           << ",\"backend\":\"" << json_escape(state.srota_turn.backend_name()) << "\""
           << ",\"used_va_hint\":" << (tr.used_va_hint ? "true" : "false")
           << ",\"latest_user_eot\":" << tr.latest_user_eot()
           << ",\"latest_user_int\":" << tr.latest_user_int()
           << ",\"total_ms\":" << tr.total_ms
           << ",\"user_eot\":[";
        for (size_t i = 0; i < tr.user_eot.size(); ++i) { if (i) js << ","; js << tr.user_eot[i]; }
        js << "],\"user_int\":[";
        for (size_t i = 0; i < tr.user_int.size(); ++i) { if (i) js << ","; js << tr.user_int[i]; }
        js << "]}";
        const std::string out = js.str();
        send_http_response(fd, 200, "OK", "application/json", out.data(), out.size());
        close_socket(fd);
        return;
    }

    // Proactive Event-Triggered Spoken Turns (arXiv:2608.28630): POST /v1/realtime/proactive
    if (method == "POST" && path == "/v1/realtime/proactive") {
        std::string text, voice, urgency = "normal";
        double cd = -1.0;
        if (!json_get_string(body, "text", text) || text.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing text\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        (void) json_get_string(body, "voice", voice);
        (void) json_get_string(body, "urgency", urgency);
        (void) json_get_number(body, "cooldown_s", cd);
        const bool queued = state.enqueue_proactive(text, voice, urgency, static_cast<int>(cd));
        std::ostringstream js;
        js << "{\"queued\":" << (queued ? "true" : "false")
           << ",\"queue_depth\":" << state.proactive_depth()
           << ",\"urgency\":\"" << json_escape(urgency) << "\"}";
        const std::string out = js.str();
        send_http_response(fd, queued ? 202 : 429, queued ? "Accepted" : "Too Many Requests",
                           "application/json", out.data(), out.size());
        close_socket(fd);
        return;
    }

    // Conversational Async Task Delegation (zero-VRAM, AmphionLive-style non-blocking task callbacks):
    // GET/POST /v1/realtime/tasks, POST /v1/realtime/tasks/<id>/(progress|complete|fail), DELETE /v1/realtime/tasks/<id>
    if (method == "GET" && path == "/v1/realtime/tasks") {
        const auto list = state.task_delegator.snapshot();
        std::ostringstream js;
        js << "{\"active_count\":" << state.task_delegator.active_count()
           << ",\"pending_speech_count\":" << state.task_delegator.pending_speech_count()
           << ",\"tasks\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) js << ",";
            const auto & t = list[i];
            js << "{\"id\":\"" << json_escape(t.id)
               << "\",\"label\":\"" << json_escape(t.label)
               << "\",\"status\":\"" << llama_voice::delegated_task_status_name(t.status)
               << "\",\"progress_pct\":" << t.progress_pct
               << ",\"latest_message\":\"" << json_escape(t.latest_message)
               << "\",\"result_text\":\"" << json_escape(t.result_text)
               << "\",\"ack_spoken\":" << (t.ack_spoken ? "true" : "false")
               << ",\"final_spoken\":" << (t.final_spoken ? "true" : "false")
               << ",\"progress_min_interval_ms\":" << t.progress_min_interval_ms << "}";
        }
        js << "]}";
        const std::string out = js.str();
        send_http_response(fd, 200, "OK", "application/json", out.data(), out.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/realtime/tasks") {
        std::string label, ack_text, voice, sess_id, explicit_id;
        double interval_ms = 8000.0;
        (void) json_get_string(body, "label", label);
        (void) json_get_string(body, "ack_text", ack_text);
        (void) json_get_string(body, "voice", voice);
        (void) json_get_string(body, "session_id", sess_id);
        (void) json_get_string(body, "id", explicit_id);
        (void) json_get_number(body, "progress_min_interval_ms", interval_ms);
        bool ack_queued = false;
        const std::string tid = state.task_delegator.create_task(
            label, ack_text, voice, sess_id, static_cast<int>(interval_ms),
            ServerState::now_ms(), &ack_queued, explicit_id);
        std::ostringstream js;
        js << "{\"task_id\":\"" << json_escape(tid)
           << "\",\"label\":\"" << json_escape(label.empty() ? "Background task" : label)
           << "\",\"status\":\"running\",\"ack_queued\":" << (ack_queued ? "true" : "false")
           << ",\"active_count\":" << state.task_delegator.active_count()
           << ",\"pending_speech_count\":" << state.task_delegator.pending_speech_count() << "}";
        const std::string out = js.str();
        send_http_response(fd, 201, "Created", "application/json", out.data(), out.size());
        close_socket(fd);
        return;
    }

    if (path.rfind("/v1/realtime/tasks/", 0) == 0) {
        const std::string rest = path.substr(std::strlen("/v1/realtime/tasks/"));
        const size_t slash = rest.find('/');
        const std::string tid    = (slash == std::string::npos) ? rest : rest.substr(0, slash);
        const std::string action = (slash == std::string::npos) ? std::string{} : rest.substr(slash + 1);

        if (method == "DELETE" && action.empty() && !tid.empty()) {
            const bool ok = state.task_delegator.cancel_task(tid, ServerState::now_ms());
            const std::string out = "{\"task_id\":\"" + json_escape(tid) +
                                    "\",\"cancelled\":" + (ok ? "true" : "false") + "}";
            send_http_response(fd, ok ? 200 : 404, ok ? "OK" : "Not Found", "application/json", out.data(), out.size());
            close_socket(fd);
            return;
        }
        if (method == "POST" && action == "progress" && !tid.empty()) {
            std::string text;
            double pct = -1.0;
            bool force_speak = false;
            (void) json_get_string(body, "text", text);
            (void) json_get_number(body, "pct", pct);
            (void) json_get_bool(body, "force_speak", force_speak);
            bool spoken_queued = false;
            const bool ok = state.task_delegator.post_progress(
                tid, text, static_cast<int>(pct), force_speak, ServerState::now_ms(), &spoken_queued);
            if (!ok) {
                const std::string e = "{\"error\":{\"message\":\"unknown or non-running task_id\"}}";
                send_http_response(fd, 404, "Not Found", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            std::ostringstream js;
            js << "{\"task_id\":\"" << json_escape(tid)
               << "\",\"pct\":" << static_cast<int>(pct)
               << ",\"spoken_queued\":" << (spoken_queued ? "true" : "false")
               << ",\"pending_speech_count\":" << state.task_delegator.pending_speech_count() << "}";
            const std::string out = js.str();
            send_http_response(fd, 200, "OK", "application/json", out.data(), out.size());
            close_socket(fd);
            return;
        }
        if (method == "POST" && (action == "complete" || action == "fail") && !tid.empty()) {
            std::string text, urgency = "normal";
            (void) json_get_string(body, "text", text);
            (void) json_get_string(body, "urgency", urgency);
            const bool is_fail = (action == "fail");
            const bool ok = state.task_delegator.complete_task(tid, text, urgency, ServerState::now_ms(), is_fail);
            if (!ok) {
                const std::string e = "{\"error\":{\"message\":\"unknown task_id\"}}";
                send_http_response(fd, 404, "Not Found", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            std::ostringstream js;
            js << "{\"task_id\":\"" << json_escape(tid)
               << "\",\"status\":\"" << (is_fail ? "failed" : "completed")
               << "\",\"queued\":" << (!text.empty() ? "true" : "false")
               << ",\"pending_speech_count\":" << state.task_delegator.pending_speech_count() << "}";
            const std::string out = js.str();
            send_http_response(fd, 200, "OK", "application/json", out.data(), out.size());
            close_socket(fd);
            return;
        }
    }

    // WebRTC SDP Signaling & Realtime Session Ticket: POST /v1/realtime/webrtc (or /v1/realtime/sessions)
    if (method == "POST" && (path == "/v1/realtime/webrtc" || path == "/v1/realtime/sessions")) {
        const std::string tok = llama_voice::WebRtcSignaling::make_session_token();
        std::string sdp_offer;
        if (content_type.find("application/sdp") != std::string::npos) {
            sdp_offer = body;
        } else {
            (void) json_get_string(body, "sdp", sdp_offer);
        }
        if (!sdp_offer.empty()) {
            const auto info = llama_voice::WebRtcSignaling::parse_sdp_offer(sdp_offer);
            if (!info.valid) {
                const std::string e = "{\"error\":{\"message\":\"invalid SDP offer\"}}";
                send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            const std::string ans = llama_voice::WebRtcSignaling::build_sdp_answer(info, "127.0.0.1", 5004, tok);
            if (content_type.find("application/sdp") != std::string::npos) {
                send_http_response(fd, 201, "Created", "application/sdp", ans.data(), ans.size());
            } else {
                const std::string js = "{\"id\":\"" + tok + "\",\"type\":\"answer\",\"sdp\":\"" + json_escape(ans) +
                                       "\",\"ws_url\":\"/v1/realtime?token=" + tok + "\",\"codec\":\"opus/48000\"}";
                send_http_response(fd, 201, "Created", "application/json", js.data(), js.size());
            }
            close_socket(fd);
            return;
        }
        const std::string js = "{\"id\":\"" + tok + "\",\"object\":\"realtime.session\","
                               "\"client_secret\":{\"value\":\"" + tok + "\"},"
                               "\"ws_url\":\"/v1/realtime?token=" + tok + "\","
                               "\"webrtc_url\":\"/v1/realtime/webrtc\","
                               "\"turn_engine\":\"" + std::string(state.has_srota_turn() ? "srota-turn" : "turn-controller") + "\"}";
        send_http_response(fd, 200, "OK", "application/json", js.data(), js.size());
        close_socket(fd);
        return;
    }

    auto extract_audio_payload = [&](std::vector<float> & samples, uint32_t & sr, uint32_t default_sr = 16000) -> bool {
        std::span<const uint8_t> audio_bytes(reinterpret_cast<const uint8_t *>(body.data()), body.size());
        const size_t bpos = content_type.find("boundary=");
        if (bpos != std::string::npos) {
            std::string boundary = content_type.substr(bpos + 9);
            while (!boundary.empty() && (boundary.front() == '"' || boundary.front() == ' ')) boundary.erase(boundary.begin());
            while (!boundary.empty() && (boundary.back() == '"' || boundary.back() == ';' || boundary.back() == '\r' || boundary.back() == ' ')) boundary.pop_back();
            const std::string delim = "--" + boundary;
            size_t p = body.find(delim);
            while (p != std::string::npos) {
                const size_t part_hdr = p + delim.size();
                if (part_hdr + 2 <= body.size() && body.compare(part_hdr, 2, "--") == 0) break;
                const size_t ph_end = body.find("\r\n\r\n", part_hdr);
                if (ph_end == std::string::npos) break;
                const std::string phdr = body.substr(part_hdr, ph_end - part_hdr);
                const size_t data_start = ph_end + 4;
                const size_t next_p = body.find("\r\n" + delim, data_start);
                if (next_p == std::string::npos) break;
                if (phdr.find("name=\"file\"") != std::string::npos || phdr.find("name=\"audio\"") != std::string::npos) {
                    audio_bytes = std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t *>(body.data() + data_start), next_p - data_start);
                    break;
                }
                p = next_p + 2;
            }
        }
        sr = default_sr;
        if (llama_voice::io::decode_audio_bytes(audio_bytes, samples, sr)) return true;
        if (audio_bytes.size() >= 2 && (audio_bytes.size() % 2 == 0)) {
            const size_t n = audio_bytes.size() / 2;
            samples.resize(n);
            const int16_t * p16 = reinterpret_cast<const int16_t *>(audio_bytes.data());
            for (size_t i = 0; i < n; ++i) samples[i] = static_cast<float>(p16[i]) / 32768.0f;
            sr = default_sr;
            return true;
        }
        return false;
    };

    // Omarchy voice-lite stateful streaming VAD endpoint: POST /v1/audio/vad
    // Accepts raw 16 kHz s16le PCM (or empty body with ?reset=1), X-Voice-Session header, optional ?threshold=0.5.
    if (method == "POST" && path == "/v1/audio/vad") {
        if (!state.has_vad()) {
            const std::string e = "{\"error\":\"vad model not loaded\"}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string reset_q = get_query_param("reset");
        const bool do_reset = (reset_q == "1" || reset_q == "true" || reset_q == "yes");
        float thr = 0.5f;
        const std::string thr_q = get_query_param("threshold");
        if (!thr_q.empty()) {
            try {
                const float v = std::stof(thr_q);
                if (std::isfinite(v)) thr = std::clamp(v, 0.0f, 1.0f);
            } catch (...) {}
        }
        if (body.empty() && do_reset) {
            state.vad_sessions.reset(voice_session_hdr);
            const std::string ok = "{\"prob\":0.0,\"speech\":false,\"pending\":false}";
            send_http_response(fd, 200, "OK", "application/json", ok.data(), ok.size());
            close_socket(fd);
            return;
        }
        std::vector<float> pcm;
        if (!body.empty()) {
            if ((body.size() % 2) != 0) {
                const std::string e = "{\"error\":\"odd PCM16 byte count\"}";
                send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            const size_t n = body.size() / 2;
            pcm.resize(n);
            const auto * s16 = reinterpret_cast<const int16_t *>(body.data());
            for (size_t i = 0; i < n; ++i) pcm[i] = static_cast<float>(s16[i]) / 32768.0f;
        }
        const auto vr = state.vad_sessions.score(state.vad, pcm, voice_session_hdr, do_reset, thr);
        char out[128];
        std::snprintf(out, sizeof(out), "{\"prob\":%.4f,\"speech\":%s,\"pending\":%s}",
                      static_cast<double>(vr.prob), vr.speech ? "true" : "false", vr.pending ? "true" : "false");
        send_http_response(fd, 200, "OK", "application/json", out, std::strlen(out));
        close_socket(fd);
        return;
    }

    // Omarchy voice-lite turn completion endpoint: POST /v1/audio/turn
    // Accepts WAV or raw s16le PCM (?sample_rate=16000, ?threshold=0.55); uses Srota-Turn when loaded, else Silero VAD EOT fallback.
    if (method == "POST" && path == "/v1/audio/turn") {
        if (!state.has_srota_turn() && !state.has_vad()) {
            const std::string e = "{\"error\":\"turn model not loaded\"}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        float thr = 0.55f;
        const std::string thr_q = get_query_param("threshold");
        if (!thr_q.empty()) {
            try {
                const float v = std::stof(thr_q);
                if (std::isfinite(v)) thr = std::clamp(v, 0.0f, 1.0f);
            } catch (...) {}
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr) || samples.empty()) {
            const std::string e = "{\"error\":\"invalid or empty audio payload\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::vector<float> pcm_16k;
        std::span<const float> in_16k = samples;
        if (sr != 16000 && sr > 0) {
            const size_t n16 = std::max<size_t>(1, static_cast<size_t>((static_cast<uint64_t>(samples.size()) * 16000ULL) / sr));
            pcm_16k.resize(n16);
            for (size_t i = 0; i < n16; ++i) {
                const double pos = (static_cast<double>(i) * static_cast<double>(sr)) / 16000.0;
                const size_t i0 = std::min(samples.size() - 1, static_cast<size_t>(pos));
                const size_t i1 = std::min(samples.size() - 1, i0 + 1);
                const double fr = pos - static_cast<double>(i0);
                pcm_16k[i] = static_cast<float>(samples[i0] * (1.0 - fr) + samples[i1] * fr);
            }
            in_16k = pcm_16k;
        }
        const auto t0 = std::chrono::steady_clock::now();
        float prob = 0.0f;
        const char * eng = "silero-vad";
        if (state.has_srota_turn()) {
            std::vector<float> u_vec(in_16k.begin(), in_16k.end());
            std::lock_guard<std::mutex> lk(state.use_gpu_for_srota_turn() ? state.synth_mu : state.srota_turn_mu);
            const auto tr = state.srota_turn.infer_stereo(u_vec, {});
            prob = tr.latest_user_eot();
            eng  = "srota-turn";
        } else {
            prob = llama_voice::estimate_silero_turn_eot_prob(state.vad, in_16k);
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char out[192];
        std::snprintf(out, sizeof(out),
                      "{\"complete\":%s,\"probability\":%.4f,\"elapsed_ms\":%.2f,\"engine\":\"%s\"}",
                      (prob >= thr) ? "true" : "false", static_cast<double>(prob), elapsed_ms, eng);
        send_http_response(fd, 200, "OK", "application/json", out, std::strlen(out));
        close_socket(fd);
        return;
    }

    // Engine #18 (Nemotron-3-Diarization): POST /v1/audio/diarize
    // Accepts WAV/FLAC/MP3/Opus or raw s16le PCM (?sample_rate=16000&mode=offline|streaming|low_latency&format=json|rttm|srt).
    // Automatically bridges detected speaker clusters onto enrolled WeSpeaker Person Cards when speaker_id gallery is loaded.
    if (method == "POST" && path == "/v1/audio/diarize") {
        if (!state.has_diarizer()) {
            const std::string e = "{\"error\":\"diarizer not loaded (pass --diarizer <nemotron-3-diarization.gguf>)\"}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::string mode_q = get_query_param("mode");
        if (mode_q.empty()) mode_q = state.diarizer_preset;
        std::string fmt_q = get_query_param("format");
        if (fmt_q.empty()) fmt_q = "json";

        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr) || samples.empty()) {
            const std::string e = "{\"error\":\"invalid or empty audio payload\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::vector<float> pcm_16k;
        std::span<const float> in_16k = samples;
        if (sr != 16000 && sr > 0) {
            pcm_16k = llama_voice::dsp::resample_sinc(samples, sr, 16000);
            in_16k = pcm_16k;
        }
        llama_voice::NemotronDiarResult dr;
        {
            std::lock_guard<std::mutex> dlk(state.use_gpu_for_diarizer() ? state.synth_mu : state.diarizer_mu);
            if (mode_q == "streaming" || mode_q == "low_latency" || mode_q == "v3-streaming") {
                dr = state.diarizer.diarize_streaming(in_16k, llama_voice::NemotronDiarGeometry::from_preset(mode_q));
            } else {
                dr = state.diarizer.diarize_offline(in_16k);
            }
        }
        {
            const std::string ag_q = to_lower_ascii(get_query_param("auto_guest"));
            const bool diar_auto_guest = state.speaker_auto_guest || ag_q == "1" || ag_q == "true";
            std::lock_guard<std::mutex> lk(state.speaker_id_mutex());
            // Bridge clusters onto enrolled WeSpeaker Person Cards (and optional auto-guests) if available
            std::string spk_err;
            if (state.has_speaker_id() && state.ensure_speaker_id_loaded_locked(&spk_err) &&
                (state.speaker_id.gallery_size() > 0 || diar_auto_guest)) {
                std::map<int, std::string> id_to_name;
                bool guests_dirty = false;
                for (int sid = 0; sid < dr.num_speakers; ++sid) {
                    std::vector<float> spk_pcm;
                    for (const auto & seg : dr.segments) {
                        if (seg.speaker_id != sid) continue;
                        const size_t s0 = static_cast<size_t>(std::max(0.0, seg.start_s) * 16000.0);
                        const size_t s1 = std::min(in_16k.size(), static_cast<size_t>(std::max(0.0, seg.end_s) * 16000.0));
                        if (s1 > s0 && spk_pcm.size() < 16000u * 8u) {
                            const size_t take = std::min(s1 - s0, 16000u * 8u - spk_pcm.size());
                            spk_pcm.insert(spk_pcm.end(), in_16k.begin() + static_cast<ptrdiff_t>(s0),
                                           in_16k.begin() + static_cast<ptrdiff_t>(s0 + take));
                        }
                    }
                    if (spk_pcm.size() >= 16000u) {
                        auto er = state.speaker_id.embed(spk_pcm, 16000);
                        auto m  = state.speaker_id.identify(er.embedding, 0.38f, 0.06f);
                        if (m.name != "unknown") {
                            llama_voice::SpeakerPersonCard sc;
                            if (state.speaker_id.get_person_card(m.name, sc) && !sc.display_name.empty()) {
                                id_to_name[sid] = sc.display_name;
                            } else {
                                id_to_name[sid] = m.name;
                            }
                        } else if (diar_auto_guest && spk_pcm.size() >= 32000u) {
                            llama_voice::GuestObserveOptions gopts;
                            gopts.speech_s = static_cast<double>(spk_pcm.size()) / 16000.0;
                            gopts.rms_dbfs = -20.0f;
                            gopts.room     = "diarize";
                            auto gr = state.speaker_id.observe_unmatched_speech(er.embedding, gopts);
                            if (gr.matched_or_created && !gr.guest_id.empty()) {
                                id_to_name[sid] = gr.guest_id;
                                guests_dirty = true;
                            }
                        }
                    }
                }
                if (guests_dirty && !state.speaker_dir.empty()) {
                    (void) state.speaker_id.save_gallery_dir(state.speaker_dir);
                }
                for (auto & seg : dr.segments) {
                    auto it = id_to_name.find(seg.speaker_id);
                    if (it != id_to_name.end()) seg.label = it->second;
                }
            }
        }
        state.last_diar_active_speakers.store(dr.max_concurrent_speakers);
        state.last_diar_overlap_ratio.store(static_cast<float>(dr.overlap_ratio));

        if (fmt_q == "rttm") {
            const std::string body_out = dr.to_rttm("audio");
            send_http_response(fd, 200, "OK", "text/plain; charset=utf-8", body_out.data(), body_out.size());
        } else if (fmt_q == "srt") {
            const std::string body_out = dr.to_srt();
            send_http_response(fd, 200, "OK", "text/plain; charset=utf-8", body_out.data(), body_out.size());
        } else {
            const std::string body_out = dr.to_json();
            send_http_response(fd, 200, "OK", "application/json", body_out.data(), body_out.size());
        }
        close_socket(fd);
        return;
    }

    // Engine #19 (VoxLock): POST /v1/audio/isolate/enroll?speaker=<name>
    if (method == "POST" && path == "/v1/audio/isolate/enroll") {
        if (!state.has_voxlock()) {
            const std::string e = "{\"error\":\"voxlock not loaded (pass --voxlock <voxlock.gguf>)\"}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string spk_name = get_query_param("speaker");
        if (spk_name.empty()) spk_name = "default";
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr) || samples.empty()) {
            const std::string e = "{\"error\":\"invalid or empty reference audio\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        auto enr = state.voxlock.enroll(samples, static_cast<int>(sr), spk_name);
        if (!enr.valid()) {
            const std::string e = "{\"error\":\"voxlock enrollment failed\"}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const double enr_ms = enr.enroll_ms;
        const int n_ctx = enr.n_ctx_frames;
        {
            std::lock_guard<std::mutex> lk(state.voxlock_mu);
            state.voxlock_enrollments[spk_name] = std::move(enr);
        }
        char out[256];
        std::snprintf(out, sizeof(out),
                      "{\"enrolled\":true,\"speaker\":\"%s\",\"ctx_frames\":%d,\"enroll_ms\":%.2f}",
                      json_escape(spk_name).c_str(), n_ctx, enr_ms);
        send_http_response(fd, 200, "OK", "application/json", out, std::strlen(out));
        close_socket(fd);
        return;
    }

    // Engine #19 (VoxLock): POST /v1/audio/isolate?speaker=<name>&sample_rate=16000
    if (method == "POST" && path == "/v1/audio/isolate") {
        if (!state.has_voxlock()) {
            const std::string e = "{\"error\":\"voxlock not loaded (pass --voxlock <voxlock.gguf>)\"}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string spk_name = get_query_param("speaker");
        llama_voice::VoxLockEnrollment enr_copy;
        {
            std::lock_guard<std::mutex> lk(state.voxlock_mu);
            if (spk_name.empty() && !state.voxlock_enrollments.empty()) {
                spk_name = state.voxlock_enrollments.begin()->first;
            }
            auto it = state.voxlock_enrollments.find(spk_name);
            if (it == state.voxlock_enrollments.end()) {
                const std::string e = "{\"error\":\"no target speaker enrolled (POST /v1/audio/isolate/enroll?speaker=name or pass --voxlock-target name=ref.wav)\"}";
                send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            enr_copy = it->second;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr) || samples.empty()) {
            const std::string e = "{\"error\":\"invalid or empty mixture audio\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::VoxLockStats st{};
        auto iso = state.voxlock.isolate(samples, static_cast<int>(sr), enr_copy, &st, 64);
        std::vector<int16_t> pcm(iso.size());
        for (size_t i = 0; i < iso.size(); ++i) {
            pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(iso[i], -1.0f, 1.0f) * 32767.0f));
        }
        auto wav = llama_voice::io::encode_wav_pcm16(pcm, sr);
        std::ostringstream hdrs;
        hdrs << "X-Sample-Rate: " << sr << "\r\n"
             << "X-Target-Speaker: " << spk_name << "\r\n"
             << "X-Elapsed-Ms: " << std::fixed << std::setprecision(2) << st.total_ms << "\r\n";
        send_http_response(fd, 200, "OK", "audio/wav",
                           reinterpret_cast<const char *>(wav.data()), wav.size(), hdrs.str());
        close_socket(fd);
        return;
    }

    if (method == "DELETE" && path == "/v1/audio/voices") {
        const std::string raw_name = get_query_param("name");
        std::string safe_name;
        for (char c : raw_name) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (std::isalnum(uc) || c == '_' || c == '-') safe_name.push_back(c);
        }
        if (safe_name.empty() || safe_name != raw_name) {
            const std::string e = "{\"error\":{\"message\":\"invalid or missing ?name=<voice> (use letters, digits, _ or -)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        bool deleted_file = false;
        const bool removed = state.remove_voice_locked(safe_name, &deleted_file);
        std::ostringstream js;
        js << "{\"removed\":" << (removed ? "true" : "false")
           << ",\"name\":\"" << json_escape(safe_name) << "\""
           << ",\"deleted_file\":" << (deleted_file ? "true" : "false") << "}";
        const std::string s = js.str();
        send_http_response(fd, removed ? 200 : 404, removed ? "OK" : "Not Found", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] DELETE /v1/audio/voices name=%s removed=%d file_deleted=%d\n",
                     safe_name.c_str(), removed ? 1 : 0, deleted_file ? 1 : 0);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/voices/clone") {
        if (!state.has_clone()) {
            const std::string e = "{\"error\":{\"message\":\"Voice cloning not enabled (pass --clone-encoder <higgs-codec-encoder-f16.gguf> with --reverb and --dac)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const auto t_req0 = std::chrono::steady_clock::now();
        std::vector<float> samples;
        uint32_t sr = 16000;
        if (!extract_audio_payload(samples, sr) || samples.empty() || sr == 0) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload (expected WAV/FLAC/MP3/Opus or PCM16)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        auto get_form_or_query = [&](const std::string & key) -> std::string {
            std::string qv = get_query_param(key);
            if (!qv.empty()) return qv;
            const std::string needle = "name=\"" + key + "\"";
            const size_t mp = body.find(needle);
            if (mp != std::string::npos) {
                const size_t hs = body.find("\r\n\r\n", mp);
                if (hs != std::string::npos) {
                    const size_t vs = hs + 4;
                    const size_t ve = body.find("\r\n--", vs);
                    if (ve != std::string::npos) {
                        std::string v = body.substr(vs, ve - vs);
                        while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
                        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                        return v;
                    }
                }
            }
            return {};
        };

        const std::string raw_name = get_form_or_query("name");
        std::string safe_name;
        for (char c : raw_name) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (std::isalnum(uc) || c == '_' || c == '-') safe_name.push_back(static_cast<char>(std::tolower(uc)));
            else if (c == ' ') safe_name.push_back('_');
        }
        while (!safe_name.empty() && (safe_name.front() == '_' || safe_name.front() == '-')) safe_name.erase(safe_name.begin());
        if (safe_name.empty() || safe_name.size() > 48) {
            const std::string e = "{\"error\":{\"message\":\"missing or invalid voice name (1-48 chars: letters, digits, _ or -)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        const double audio_s = static_cast<double>(samples.size()) / static_cast<double>(sr);
        if (audio_s < 0.8) {
            const std::string e = "{\"error\":{\"message\":\"reference audio too short (need at least 1.0 second of clear speech)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const size_t max_samples = static_cast<size_t>(sr) * 20;
        if (samples.size() > max_samples) {
            samples.resize(max_samples);
        }

        std::string lang = get_form_or_query("language");
        if (lang.empty()) lang = "en";
        std::string transcript = get_form_or_query("transcript");
        bool auto_transcribed = false;
        double stt_ms = 0.0;
        if (transcript.empty() && state.has_stt()) {
            auto tr = state.transcribe_detailed_locked(samples, sr, lang, false);
            transcript = tr.text;
            stt_ms = tr.total_ms;
            auto_transcribed = !transcript.empty();
        }
        if (transcript.empty()) {
            const std::string e = "{\"error\":{\"message\":\"transcript is required (or enable --stt for automatic transcription of reference audio)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        const std::string persist_s = get_form_or_query("persist");
        const bool want_persist = (persist_s != "0" && persist_s != "false");

        llama_voice::VoiceProfile vp;
        llama_voice::HiggsEncodeStats enc_stats{};
        bool persisted = false;
        std::string saved_path;
        std::string clone_err;
        double load_ms = 0.0;
        {
            std::lock_guard<std::mutex> lk(state.synth_mu);
            const auto t_ld0 = std::chrono::steady_clock::now();
            void * shared_bk = state.ensure_gpu_backend_locked();
            llama_voice::HiggsCodecEncoder enc;
            llama_voice::HiggsEncoderLoadOptions eopts;
            eopts.use_vulkan     = state.load_opts.use_vulkan;
            eopts.gpu_device     = state.load_opts.gpu_device;
            eopts.cpu_threads    = state.load_opts.cpu_threads;
            eopts.shared_backend = shared_bk;
            if (!enc.load(state.clone_encoder_path, eopts, &clone_err)) {
                const std::string e = "{\"error\":{\"message\":\"failed to load clone encoder: " + json_escape(clone_err) + "\"}}";
                send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ld0).count();
            try {
                vp = enc.enroll(samples, static_cast<int>(sr), transcript, safe_name, lang, true, &enc_stats);
            } catch (const std::exception & ex) {
                enc.unload();
                const std::string e = "{\"error\":{\"message\":\"voice cloning failed: " + json_escape(ex.what()) + "\"}}";
                send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            // Immediately release HiggsCodecEncoder weights -> 0 MB idle VRAM/RAM!
            enc.unload();

            state.register_voice_profile_unlocked(safe_name, vp);
            if (want_persist && !state.voices_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(state.voices_dir, ec);
                const auto dst = std::filesystem::path(state.voices_dir) / (safe_name + ".voice");
                std::string serr;
                if (vp.save_binary(dst.string(), &serr)) {
                    persisted = true;
                    saved_path = dst.filename().string();
                } else {
                    std::fprintf(stderr, "[HTTP] Warning: could not persist cloned voice %s: %s\n",
                                 dst.string().c_str(), serr.c_str());
                }
            }
            state.last_activity_ms.store(ServerState::now_ms());
        }

        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req0).count();
        std::ostringstream js;
        js << "{\"ok\":true,\"name\":\"" << json_escape(safe_name) << "\""
           << ",\"variants\":[\"" << json_escape(safe_name) << "\",\"" << json_escape(safe_name) << "_fast\",\""
           << json_escape(safe_name) << "_studio\",\"" << json_escape(safe_name) << "_brisk\",\"" << json_escape(safe_name) << "_mild\"]"
           << ",\"transcript\":\"" << json_escape(transcript) << "\""
           << ",\"language\":\"" << json_escape(lang) << "\""
           << ",\"auto_transcribed\":" << (auto_transcribed ? "true" : "false")
           << ",\"audio_s\":" << audio_s
           << ",\"frames\":" << vp.n_frames
           << ",\"speech_frames\":" << enc_stats.speech_frames
           << ",\"persisted\":" << (persisted ? "true" : "false")
           << ",\"saved_file\":\"" << json_escape(saved_path) << "\""
           << ",\"stt_ms\":" << stt_ms
           << ",\"load_ms\":" << load_ms
           << ",\"encode_ms\":" << enc_stats.total_ms
           << ",\"total_ms\":" << total_ms << "}";
        const std::string out_s = js.str();
        char chdr[160];
        std::snprintf(chdr, sizeof(chdr), "X-Clone-Ms: %.1f\r\nX-Encode-Ms: %.1f\r\n", total_ms, enc_stats.total_ms);
        send_http_response(fd, 200, "OK", "application/json", out_s.data(), out_s.size(), chdr);
        std::fprintf(stderr, "[HTTP] /v1/audio/voices/clone name=%s audio=%.2fs frames=%d auto_stt=%d persisted=%d (load=%.1fms enc=%.1fms total=%.1fms)\n",
                     safe_name.c_str(), audio_s, vp.n_frames, auto_transcribed ? 1 : 0, persisted ? 1 : 0,
                     load_ms, enc_stats.total_ms, total_ms);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/embeddings") {
        if (!state.has_omni()) {
            const std::string e = "{\"error\":{\"message\":\"Omni audio encoder not configured (pass --omni <mmproj.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid WAV or PCM16 payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        auto res = state.encode_omni_locked(samples, sr);
        double rms = 0.0;
        for (float x : res.embeddings) rms += static_cast<double>(x) * x;
        rms = std::sqrt(rms / std::max<size_t>(1, res.embeddings.size()));
        char xhdr[256];
        std::snprintf(xhdr, sizeof(xhdr),
                      "X-Encode-Ms: %.2f\r\nX-Tokens: %d\r\nX-Proj-Dim: %d\r\n",
                      res.total_ms, res.n_tokens, res.proj_dim);
        const bool want_bin = (query.find("format=f32") != std::string::npos) ||
                              (accept_hdr.find("application/octet-stream") != std::string::npos);
        if (want_bin) {
            send_http_response(fd, 200, "OK", "application/octet-stream",
                               res.embeddings.data(), res.embeddings.size() * sizeof(float), xhdr);
        } else {
            std::ostringstream js;
            js << "{\"model\":\"lfm3-omni-audio\",\"n_tokens\":" << res.n_tokens
               << ",\"proj_dim\":" << res.proj_dim
               << ",\"n_mel_frames\":" << res.n_mel_frames
               << ",\"audio_s\":" << res.audio_s
               << ",\"mel_ms\":" << res.mel_ms
               << ",\"encode_ms\":" << res.encode_ms
               << ",\"total_ms\":" << res.total_ms
               << ",\"rms\":" << rms << "}";
            const std::string s = js.str();
            send_http_response(fd, 200, "OK", "application/json", s.data(), s.size(), xhdr);
        }
        std::fprintf(stderr, "[HTTP] /v1/audio/embeddings audio=%.2fs -> [%d x %d] in %.1f ms\n",
                     res.audio_s, res.n_tokens, res.proj_dim, res.total_ms);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/speakers/enroll-step") {
        if (!state.has_speaker_id()) {
            const std::string e = "{\"error\":{\"message\":\"Speaker ID model not configured (pass --speaker-id <wespeaker.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string name = get_query_param("name");
        if (name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?name=<person> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string reset_s = get_query_param("reset");
        const bool reset_existing = (reset_s == "1" || reset_s == "true");
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SpeakerSampleQuality q;
        float consistency = 0.0f;
        size_t n_samples = 0;
        double infer_ms = 0.0;
        std::string tip;
        const bool accepted = state.enroll_speaker_step_locked(
            name, samples, sr, reset_existing, q, consistency, n_samples, infer_ms, tip);
        std::ostringstream js;
        js << "{\"accepted\":" << (accepted ? "true" : "false")
           << ",\"name\":\"" << json_escape(name) << "\""
           << ",\"samples_collected\":" << n_samples
           << ",\"target_samples\":5"
           << ",\"complete\":" << (n_samples >= 5 ? "true" : "false")
           << ",\"consistency\":" << consistency
           << ",\"raw_s\":" << q.raw_s
           << ",\"speech_s\":" << q.speech_s
           << ",\"rms_dbfs\":" << q.rms_dbfs
           << ",\"clipping_pct\":" << q.clipping_pct
           << ",\"vad_ratio\":" << q.vad_ratio
           << ",\"infer_ms\":" << infer_ms
           << ",\"tip\":\"" << json_escape(tip) << "\"}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] /v1/audio/speakers/enroll-step name=%s accepted=%d samples=%zu/5 cos=%.3f speech=%.2fs (%.1f dBFS) in %.1f ms\n",
                     name.c_str(), accepted ? 1 : 0, n_samples, consistency, q.speech_s, q.rms_dbfs, infer_ms);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/speakers/verify") {
        if (!state.has_speaker_id()) {
            const std::string e = "{\"error\":{\"message\":\"Speaker ID model not configured (pass --speaker-id <wespeaker.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SpeakerSampleQuality q;
        llama_voice::SpeakerMatch match;
        double infer_ms = 0.0;
        std::vector<float> vemb;
        const std::string ag_q = to_lower_ascii(get_query_param("auto_guest"));
        const bool want_ag = state.speaker_auto_guest || ag_q == "1" || ag_q == "true";
        const std::string aa_q = to_lower_ascii(get_query_param("auto_adapt"));
        const bool want_aa = aa_q == "1" || aa_q == "true";
        const bool matched = state.verify_speaker_locked(samples, sr, q, match, infer_ms, (want_ag || want_aa) ? &vemb : nullptr);
        llama_voice::GuestObserveResult gres;
        if (!matched && want_ag && !vemb.empty()) {
            gres = state.observe_guest_embedding_locked(
                vemb, q.speech_s, q.rms_dbfs, q.clipping_pct,
                get_query_param("room"), get_query_param("transcript"));
        }
        llama_voice::SpeakerAdaptResult ares;
        if (matched && want_aa && !vemb.empty()) {
            ares = state.adapt_speaker_embedding_locked(match.name, vemb, q.speech_s, q.rms_dbfs, q.clipping_pct);
        }
        std::string tip = matched
            ? ("Recognized " + match.name + "!")
            : (gres.matched_or_created
                ? ("Tracked as temporary " + gres.guest_id + " (claim or merge via /v1/audio/speakers/bind).")
                : (q.active_16k.empty() ? q.tip : "Not recognized as an enrolled speaker (below confidence or separation margin)."));
        std::ostringstream js;
        js << "{\"matched\":" << (matched ? "true" : "false")
           << ",\"speaker\":\"" << json_escape(match.name) << "\""
           << ",\"score\":" << match.score
           << ",\"margin\":" << match.margin
           << ",\"runner_up\":\"" << json_escape(match.runner_up) << "\""
           << ",\"runner_up_score\":" << match.runner_up_score
           << ",\"speech_s\":" << q.speech_s
           << ",\"rms_dbfs\":" << q.rms_dbfs
           << ",\"clipping_pct\":" << q.clipping_pct
           << ",\"infer_ms\":" << infer_ms;
        if (gres.matched_or_created) {
            js << ",\"guest_id\":\"" << json_escape(gres.guest_id) << "\""
               << ",\"guest_created\":" << (gres.created ? "true" : "false")
               << ",\"guest_samples\":" << gres.sample_count;
        }
        if (want_aa) {
            js << ",\"adapted\":" << (ares.accepted ? "true" : "false")
               << ",\"adapt_reason\":\"" << json_escape(ares.reason) << "\"";
        }
        llama_voice::SpeakerPersonCard vcard;
        if (matched && state.get_speaker_card_cached(match.name, vcard)) {
            js << ",\"card\":" << ServerState::speaker_card_to_json(vcard);
        }
        js << ",\"tip\":\"" << json_escape(tip) << "\"}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] /v1/audio/speakers/verify -> %s (score=%.3f, margin=%.3f, runner=%s) in %.1f ms\n",
                     match.name.c_str(), match.score, match.margin, match.runner_up.c_str(), infer_ms);
        close_socket(fd);
        return;
    }

    // Outlier-Guarded Continuous Adaptation: POST /v1/audio/speakers/adapt?name=<speaker>
    if (method == "POST" && path == "/v1/audio/speakers/adapt") {
        if (!state.has_speaker_id()) {
            const std::string e = "{\"error\":{\"message\":\"speaker ID not enabled (pass --speaker-id <gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string name = get_query_param("name");
        if (name.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing ?name=<speaker> query parameter\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::vector<float> samples;
        uint32_t sr = 16000;
        if (!extract_audio_payload(samples, sr, 16000) || samples.empty()) {
            const std::string e = "{\"error\":{\"message\":\"invalid or empty audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SpeakerSampleQuality q;
        double infer_ms = 0.0;
        const auto ares = state.adapt_speaker_audio_locked(name, samples, sr, q, infer_ms);
        std::ostringstream js;
        js << "{\"accepted\":" << (ares.accepted ? "true" : "false")
           << ",\"name\":\"" << json_escape(name) << "\""
           << ",\"reason\":\"" << json_escape(ares.reason) << "\""
           << ",\"anchor_cos\":" << ares.anchor_cos
           << ",\"margin\":" << ares.margin
           << ",\"adapted_count\":" << ares.adapted_count
           << ",\"speech_s\":" << q.speech_s
           << ",\"rms_dbfs\":" << q.rms_dbfs
           << ",\"infer_ms\":" << infer_ms << "}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/speaker") {
        if (!state.has_speaker_id()) {
            const std::string e = "{\"error\":{\"message\":\"Speaker ID model not configured (pass --speaker-id <wespeaker.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string enroll_name;
        if (const size_t ep = query.find("enroll="); ep != std::string::npos) {
            size_t ee = query.find('&', ep + 7);
            enroll_name = query.substr(ep + 7, ee == std::string::npos ? std::string::npos : ee - (ep + 7));
        }
        llama_voice::SpeakerMatch match;
        auto res = state.embed_speaker_locked(samples, sr, enroll_name, match);
        std::ostringstream js;
        js << "{\"model\":\"wespeaker-resnet34\",\"emb_dim\":" << res.embedding.size()
           << ",\"audio_s\":" << res.audio_s
           << ",\"fbank_ms\":" << res.fbank_ms
           << ",\"infer_ms\":" << res.infer_ms
           << ",\"total_ms\":" << res.total_ms
           << ",\"speaker\":\"" << json_escape(match.name) << "\""
           << ",\"score\":" << match.score
           << ",\"enrolled\":" << (!enroll_name.empty() ? "true" : "false");
        llama_voice::SpeakerPersonCard scard;
        if (state.get_speaker_card_cached(match.name, scard)) {
            js << ",\"card\":" << ServerState::speaker_card_to_json(scard);
        }
        js << ",\"embedding\":[";
        for (size_t i = 0; i < res.embedding.size(); ++i) {
            if (i) js << ",";
            js << res.embedding[i];
        }
        js << "]}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        std::fprintf(stderr, "[HTTP] /v1/audio/speaker audio=%.2fs -> %s (cos=%.4f) in %.1f ms\n",
                     res.audio_s, match.name.c_str(), match.score, res.total_ms);
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/voice/context") {
        const std::string s = state.build_voice_context_json();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/aec/status") {
        const std::string s = state.build_aec_status_json();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/wake/events") {
        size_t lim = 25;
        const std::string lim_s = get_query_param("limit");
        if (!lim_s.empty()) {
            const int v = std::atoi(lim_s.c_str());
            if (v > 0) lim = static_cast<size_t>(v);
        }
        const std::string s = state.build_wake_events_json(lim);
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/wake/recent") {
        size_t lim = llama_voice::WakeAsrTurnLog::kMaxTurns;
        const std::string lim_s = get_query_param("limit");
        if (!lim_s.empty()) {
            const int v = std::atoi(lim_s.c_str());
            if (v > 0) lim = static_cast<size_t>(v);
        }
        const std::string kind_f = get_query_param("kind");
        const std::string s = state.wake_asr_log.build_recent_json(lim, kind_f);
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "GET" && path == "/v1/wake/stats") {
        const std::string s = state.wake_asr_log.build_stats_json(
            state.wake_custom_phrases,
            state.wake_voxlock_mode,
            state.voxlock.is_loaded(),
            state.wake_nearmiss_checked.load(),
            state.wake_nearmiss_rescued.load(),
            state.wake_vad_checked.load(),
            state.wake_vad_rescued.load());
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/wake/verify") {
        if (!state.has_wake()) {
            const std::string e = "{\"error\":{\"message\":\"Wake word model not configured (pass --wake <openwakeword.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid WAV or PCM16 payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::vector<float> resampled;
        std::span<const float> s16k = samples;
        if (sr != 16000 && sr > 0 && !samples.empty()) {
            resampled = llama_voice::dsp::resample_sinc(samples, sr, 16000);
            s16k = resampled;
        }
        std::vector<float> derev_buf;
        if ((state.dereverb_enabled || query.find("dereverb=1") != std::string::npos) && !s16k.empty()) {
            llama_voice::dsp::DereverbConfig dcfg = state.dereverb_cfg;
            dcfg.sample_rate = 16000;
            llama_voice::dsp::OnlineDereverberator dr(dcfg);
            derev_buf = dr.process_offline(s16k);
            s16k = derev_buf;
        }
        std::vector<int16_t> pcm16(s16k.size());
        for (size_t i = 0; i < s16k.size(); ++i) {
            pcm16[i] = static_cast<int16_t>(std::lround(std::clamp(s16k[i], -1.0f, 1.0f) * 32767.0f));
        }
        std::string req_model;
        if (const size_t mp = query.find("model="); mp != std::string::npos) {
            size_t end = query.find('&', mp + 6);
            req_model = query.substr(mp + 6, end == std::string::npos ? std::string::npos : (end - (mp + 6)));
        }
        if (req_model.empty() && !state.wake.models().empty()) req_model = state.wake.models().front().name;
        const bool sim_playback = (query.find("playback=1") != std::string::npos);

        // Append 0.5 s silence tail so finite WAV clips flush openWakeWord's trailing mel/embedding windows
        // (matching live streaming where frames continue arriving after the wake word).
        std::vector<int16_t> scan_pcm = pcm16;
        scan_pcm.resize(scan_pcm.size() + 8000, 0);
        llama_voice::WakeWordSession sess(state.wake, {req_model}, state.wake_cfg);
        const float floor_v = sim_playback ? state.wake_playback_floor : 0.0f;
        std::vector<llama_voice::WakeWordDetection> hits;
        bool                                        has_accepted_stage1 = false;
        WakeVerifyResult                            ver;
        ver.accepted = false;
        ver.reason   = "stage1_below_threshold";
        bool                                        has_nm = false;
        llama_voice::WakeWordDetection              best_nm;
        std::vector<int16_t>                        nm_window;
        std::vector<float>                          nm_clean_window;
        std::vector<float>                          clean_stream_all;
        if (sess.has_dpdfnet_branch()) clean_stream_all.reserve(scan_pcm.size());
        size_t                                      prev_dpdf_total = 0;
        for (size_t off = 0; off < scan_pcm.size() && !has_accepted_stage1; off += 1280) {
            const size_t n = std::min<size_t>(1280, scan_pcm.size() - off);
            auto h = sess.process(std::span<const int16_t>(scan_pcm.data() + off, n), floor_v);
            if (sess.has_dpdfnet_branch()) {
                const size_t cur_dpdf = sess.total_dpdf_samples();
                if (cur_dpdf > prev_dpdf_total) {
                    auto chunk_c = sess.recent_dpdfnet_audio_16k(cur_dpdf - prev_dpdf_total);
                    clean_stream_all.insert(clean_stream_all.end(), chunk_c.begin(), chunk_c.end());
                    prev_dpdf_total = cur_dpdf;
                }
            }
            for (const auto & det : h) {
                if (!det.is_nearmiss) {
                    auto hw = sess.recent_audio_16k(40000);
                    std::vector<float> hcw;
                    if (sess.has_dpdfnet_branch() && state.wake_cfg.dpdfnet_blend >= 0.70f) {
                        hcw = sess.recent_dpdfnet_audio_16k(40000);
                    }
                    auto v = state.verify_wake_stage2(
                        det,
                        hw.empty() ? std::span<const int16_t>(pcm16) : std::span<const int16_t>(hw),
                        sim_playback,
                        hcw);
                    if (hits.empty() || v.accepted || det.probability > hits.front().probability) {
                        hits = {det};
                        ver  = v;
                    }
                    if (v.accepted) {
                        has_accepted_stage1 = true;
                        break;
                    }
                    // Mirror live handle_wyoming_client: clear refractory on rejected weak spike
                    // so a real peak arriving 160 ms later in the same utterance is not blocked!
                    sess.clear_refractory(det.model);
                } else if (det.is_nearmiss && (!has_nm || det.probability > best_nm.probability)) {
                    has_nm  = true;
                    best_nm = det;
                    nm_window = sess.recent_audio_16k(40000);
                    if (sess.has_dpdfnet_branch() && state.wake_cfg.dpdfnet_blend >= 0.70f) {
                        nm_clean_window = sess.recent_dpdfnet_audio_16k(40000);
                    }
                }
            }
        }
        const float peak = sess.peak_score(req_model);
        if (!has_accepted_stage1 && has_nm) {
            auto nm_ver = state.verify_wake_stage2(
                best_nm,
                nm_window.empty() ? std::span<const int16_t>(pcm16) : std::span<const int16_t>(nm_window),
                sim_playback,
                nm_clean_window);
            if (nm_ver.accepted || hits.empty()) {
                hits = {best_nm};
                ver  = std::move(nm_ver);
            }
        }
        const bool stage1_hit = !hits.empty();
        bool from_vad_spotter = false;
        // Stage-1B fallback: VAD-gated phonetic wake spotter (exact parity with live handle_wyoming_client:
        // dual clean+raw Silero VAD with quiet raw-VAD boost, continuous-noise saturation guard,
        // Schmitt hysteresis 0.36 onset / 0.24 hold, and aligned raw+clean burst slicing).
        if (!ver.accepted && state.wake_vad_spotter && state.has_stt()) {
            const bool self_blocked = (ver.reason.rfind("self_voice", 0) == 0);
            if (!self_blocked) {
                const bool has_dual = sess.has_dpdfnet_branch() && !clean_stream_all.empty();
                const std::vector<float> clean_all = has_dual
                    ? clean_stream_all
                    : std::vector<float>(s16k.begin(), s16k.end());
                const size_t align_n = std::min(clean_all.size(), scan_pcm.size());
                struct VsBurst {
                    std::vector<int16_t> raw;
                    std::vector<float>   clean;
                };
                std::vector<VsBurst> bursts;
                if (state.has_vad() && align_n >= 512) {
                    constexpr size_t kVWin = llama_voice::SileroVadModel::kWindowSamples;
                    auto vst_clean = state.vad.make_state();
                    auto vst_raw   = state.vad.make_state();
                    const float vs_start_th = std::min(0.36f, state.vad_threshold);
                    const float vs_cont_th  = std::min(0.24f, vs_start_th);

                    auto score_vad_quiet_boosted = [&](const float * ptr, llama_voice::SileroVadModel::State & st, float max_gain) -> float {
                        float tmp[kVWin];
                        double sum2 = 0.0;
                        for (size_t k = 0; k < kVWin; ++k) {
                            tmp[k] = ptr[k];
                            sum2 += static_cast<double>(ptr[k]) * static_cast<double>(ptr[k]);
                        }
                        const float rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(kVWin)));
                        if (rms > 1.5e-3f && rms < 0.050f) {
                            const float gain = std::min(max_gain, 0.080f / rms);
                            for (size_t k = 0; k < kVWin; ++k) {
                                tmp[k] = std::clamp(tmp[k] * gain, -1.0f, 1.0f);
                            }
                        }
                        return state.vad.process_chunk(std::span<const float>(tmp, kVWin), st);
                    };

                    const size_t n_frames = align_n / kVWin;
                    std::vector<float> probs(n_frames, 0.0f);
                    int raw_cont_sp = 0;
                    for (size_t fi = 0; fi < n_frames; ++fi) {
                        const float vp_clean = score_vad_quiet_boosted(
                            clean_all.data() + fi * kVWin, vst_clean, 6.0f);
                        float vp = vp_clean;
                        if (has_dual) {
                            float rbuf[kVWin];
                            const int16_t * rp = scan_pcm.data() + fi * kVWin;
                            for (size_t k = 0; k < kVWin; ++k) rbuf[k] = static_cast<float>(rp[k]) / 32768.0f;
                            const float vp_raw = score_vad_quiet_boosted(rbuf, vst_raw, 4.0f);
                            if (vp_raw >= vs_start_th) {
                                raw_cont_sp = std::min(100, raw_cont_sp + 1);
                            } else {
                                raw_cont_sp = 0;
                            }
                            if (raw_cont_sp <= 40) {
                                vp = std::max(vp_clean, vp_raw);
                            }
                        }
                        probs[fi] = vp;
                    }

                    size_t fi = 0;
                    while (fi < n_frames && bursts.size() < 6) {
                        // Arm on 2 consecutive frames >= vs_start_th OR 1 strong peak >= 0.50 + continuation >= vs_cont_th
                        bool armed = false;
                        while (fi < n_frames) {
                            if (probs[fi] >= vs_start_th) {
                                const bool next_ok = (fi + 1 < n_frames) &&
                                    ((probs[fi + 1] >= vs_start_th) || (probs[fi] >= 0.50f && probs[fi + 1] >= vs_cont_th));
                                if (next_ok) { armed = true; break; }
                            }
                            ++fi;
                        }
                        if (!armed || fi >= n_frames) break;
                        const int first_sp = static_cast<int>(fi);
                        int last_sp = first_sp;
                        int sp_cnt  = 1;
                        ++fi;
                        while (fi < n_frames) {
                            if (probs[fi] >= vs_cont_th) {
                                last_sp = static_cast<int>(fi);
                                ++sp_cnt;
                                if (sp_cnt >= 52) { ++fi; break; }
                            } else if (static_cast<int>(fi) - last_sp >= 8) {
                                break;
                            }
                            ++fi;
                        }
                        if (sp_cnt < 5) continue;
                        const size_t b0 = static_cast<size_t>(std::max(0, first_sp * static_cast<int>(kVWin) - 5120));
                        const size_t b1 = std::min(align_n, static_cast<size_t>((last_sp + 1) * static_cast<int>(kVWin) + 4800));
                        if (b1 > b0 + 4800) {
                            VsBurst vb;
                            vb.raw.assign(scan_pcm.begin() + static_cast<std::ptrdiff_t>(b0),
                                          scan_pcm.begin() + static_cast<std::ptrdiff_t>(b1));
                            vb.clean.assign(clean_all.begin() + static_cast<std::ptrdiff_t>(b0),
                                            clean_all.begin() + static_cast<std::ptrdiff_t>(b1));
                            bursts.push_back(std::move(vb));
                        }
                    }
                } else if (align_n >= 4800) {
                    VsBurst vb;
                    vb.raw.assign(scan_pcm.begin(), scan_pcm.begin() + static_cast<std::ptrdiff_t>(align_n));
                    vb.clean.assign(clean_all.begin(), clean_all.begin() + static_cast<std::ptrdiff_t>(align_n));
                    bursts.push_back(std::move(vb));
                }
                for (const auto & burst : bursts) {
                    auto vs_ver = state.verify_vad_spotter(req_model, burst.raw, burst.clean, sim_playback);
                    if (vs_ver.accepted) {
                        ver = std::move(vs_ver);
                        from_vad_spotter = true;
                        break;
                    }
                    if (!stage1_hit) {
                        ver = std::move(vs_ver);
                    }
                }
            }
        }
        std::ostringstream js;
        js << "{\"model\":\"" << json_escape(req_model)
           << "\",\"peak\":" << peak
           << ",\"stage1_hit\":" << (stage1_hit ? "true" : "false")
           << ",\"hit_prob\":" << (stage1_hit ? hits.front().probability : 0.0f)
           << ",\"filtered\":" << (stage1_hit && hits.front().from_filtered ? "true" : "false")
           << ",\"from_dpdfnet\":" << (stage1_hit && hits.front().from_dpdfnet ? "true" : "false")
           << ",\"is_nearmiss\":" << (stage1_hit && hits.front().is_nearmiss ? "true" : "false")
           << ",\"from_vad_spotter\":" << (from_vad_spotter ? "true" : "false")
           << ",\"accepted\":" << (ver.accepted ? "true" : "false")
           << ",\"reason\":\"" << json_escape(ver.reason)
           << "\",\"verified_owner\":" << (ver.verified_owner ? "true" : "false")
           << ",\"speaker\":\"" << json_escape(ver.speaker)
           << "\",\"owner_cos\":" << ver.speaker_cos
           << ",\"self_cos\":" << ver.self_cos
           << ",\"stt_text\":\"" << json_escape(ver.stt_text)
           << "\",\"stt_logprob\":" << ver.stt_logprob
           << ",\"llr_avg\":" << ver.llr_avg
           << ",\"llr_min\":" << ver.llr_min
           << ",\"llr_margin\":" << ver.llr_margin
           << ",\"llr_min_margin\":" << ver.llr_min_margin
           << ",\"llr_key_avg\":" << ver.llr_key_avg
           << ",\"llr_key_min\":" << ver.llr_key_min
           << ",\"llr_key_margin\":" << ver.llr_key_margin
           << ",\"llr_phrase\":\"" << json_escape(ver.llr_phrase)
           << "\",\"llr_ms\":" << ver.llr_ms
           << ",\"verify_ms\":" << ver.ms << "}";
        const std::string s = js.str();
        send_http_response(fd, 200, "OK", "application/json", s.data(), s.size());
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/aec") {
        auto extract_part = [&](const std::string & field, std::vector<float> & out_s, uint32_t & out_sr) -> bool {
            const std::string needle = "name=\"" + field + "\"";
            const size_t mp = body.find(needle);
            if (mp == std::string::npos) return false;
            const size_t hs = body.find("\r\n\r\n", mp);
            if (hs == std::string::npos) return false;
            const size_t vs = hs + 4;
            size_t ve = body.find("\r\n--", vs);
            if (ve == std::string::npos) ve = body.size();
            const std::string_view part(body.data() + vs, ve - vs);
            return llama_voice::io::decode_audio_bytes(
                std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(part.data()), part.size()),
                out_s, out_sr);
        };
        std::vector<float> mic_s, ref_s;
        uint32_t mic_sr = 16000, ref_sr = 16000;
        const bool has_mic = extract_part("mic", mic_s, mic_sr) || extract_part("file", mic_s, mic_sr);
        const bool has_ref = extract_part("ref", ref_s, ref_sr) || extract_part("reference", ref_s, ref_sr);
        if (!has_mic || !has_ref) {
            const std::string e = "{\"error\":{\"message\":\"multipart form requires 'mic' (or 'file') and 'ref' (or 'reference') audio fields\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        if (ref_sr != mic_sr && ref_sr > 0 && mic_sr > 0) {
            ref_s = llama_voice::dsp::resample_sinc(ref_s, ref_sr, mic_sr);
        }
        llama_voice::dsp::AecConfig acfg = state.aec_cfg;
        acfg.sample_rate = 16000;
        llama_voice::dsp::AcousticEchoCanceller aec(acfg);
        llama_voice::dsp::AecStats ast{};
        auto clean_f = aec.cancel_offline(mic_s, ref_s, static_cast<int>(mic_sr), &ast);
        if (query.find("denoise=1") != std::string::npos && state.isolator_is_dpdfnet && state.dpdfnet.is_loaded()) {
            clean_f = state.dpdfnet.denoise(clean_f, static_cast<int>(mic_sr));
        }
        std::vector<int16_t> clean_pcm(clean_f.size());
        for (size_t i = 0; i < clean_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
        }
        std::vector<uint8_t> encoded;
        std::string enc_err;
        if (!llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Wav, clean_pcm, mic_sr, encoded, &enc_err)) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::fprintf(stderr, "[HTTP] /v1/audio/aec sr=%u audio=%.2fs ERLE=%.2fdB delay=%.1fms in %.1f ms\n",
                     mic_sr, ast.audio_s, ast.erle_db, ast.detected_delay_ms, ast.total_ms);
        char aec_hdr[192];
        std::snprintf(aec_hdr, sizeof(aec_hdr),
                      "X-AEC-ERLE-dB: %.2f\r\nX-AEC-Delay-Ms: %.1f\r\nX-AEC-Ms: %.1f\r\n",
                      ast.erle_db, ast.detected_delay_ms, ast.total_ms);
        send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), aec_hdr);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/beamform") {
        // Extract raw multipart file bytes (preserving all 2..8 interleaved microphone channels!)
        std::string_view raw_wav;
        if (content_type.find("multipart/form-data") != std::string::npos) {
            const size_t mp = body.find("name=\"file\"");
            if (mp != std::string::npos) {
                const size_t hs = body.find("\r\n\r\n", mp);
                if (hs != std::string::npos) {
                    const size_t vs = hs + 4;
                    size_t ve = body.find("\r\n--", vs);
                    if (ve == std::string::npos) ve = body.size();
                    raw_wav = std::string_view(body.data() + vs, ve - vs);
                }
            }
        } else {
            raw_wav = body;
        }
        auto rd16 = [&](size_t o) -> uint16_t {
            return static_cast<uint16_t>(static_cast<uint8_t>(raw_wav[o]) | (static_cast<uint16_t>(static_cast<uint8_t>(raw_wav[o + 1])) << 8));
        };
        auto rd32 = [&](size_t o) -> uint32_t {
            return static_cast<uint32_t>(rd16(o)) | (static_cast<uint32_t>(rd16(o + 2)) << 16);
        };
        uint16_t wav_fmt = 0, wav_ch = 0, wav_bits = 0;
        uint32_t wav_sr = 0;
        std::vector<float> interleaved;
        if (raw_wav.size() >= 44 && raw_wav.compare(0, 4, "RIFF") == 0 && raw_wav.compare(8, 4, "WAVE") == 0) {
            size_t pos = 12;
            while (pos + 8 <= raw_wav.size()) {
                const uint32_t csz = rd32(pos + 4);
                const size_t data_off = pos + 8;
                if (data_off + csz > raw_wav.size()) break;
                if (raw_wav.compare(pos, 4, "fmt ") == 0 && csz >= 16) {
                    wav_fmt  = rd16(data_off + 0);
                    wav_ch   = rd16(data_off + 2);
                    wav_sr   = rd32(data_off + 4);
                    wav_bits = rd16(data_off + 14);
                } else if (raw_wav.compare(pos, 4, "data") == 0 && wav_ch >= 2 && wav_ch <= 8 && wav_sr >= 8000) {
                    if (wav_fmt == 1 && wav_bits == 16) {
                        const size_t ns = csz / 2u;
                        interleaved.resize(ns);
                        const auto * p = reinterpret_cast<const int16_t *>(raw_wav.data() + data_off);
                        for (size_t i = 0; i < ns; ++i) interleaved[i] = static_cast<float>(p[i]) / 32768.0f;
                    } else if (wav_fmt == 3 && wav_bits == 32) {
                        const size_t ns = csz / 4u;
                        interleaved.resize(ns);
                        std::memcpy(interleaved.data(), raw_wav.data() + data_off, ns * sizeof(float));
                    }
                    break;
                }
                pos = data_off + csz + (csz & 1u);
            }
        }
        if (interleaved.empty() || wav_ch < 2 || wav_ch > 8) {
            const std::string e = "{\"error\":{\"message\":\"POST /v1/audio/beamform requires a 2..8 channel PCM16/F32 WAV in 'file'\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::dsp::BeamformerConfig bcfg = state.beamform_cfg;
        bcfg.channels    = static_cast<int>(wav_ch);
        bcfg.sample_rate = static_cast<int>(wav_sr);
        if (const std::string a_s = get_query_param("angle"); !a_s.empty()) {
            bcfg.target_angle_deg = std::strtof(a_s.c_str(), nullptr);
        }
        if (const std::string sp_s = get_query_param("spacing_mm"); !sp_s.empty()) {
            bcfg.mic_spacing_m = std::clamp(std::strtof(sp_s.c_str(), nullptr) / 1000.0f, 0.01f, 1.0f);
        }
        if (get_query_param("circular") == "1") bcfg.circular = true;
        llama_voice::dsp::MultiMicBeamformer bf(bcfg);
        llama_voice::dsp::BeamformerStats bst{};
        auto clean_f = bf.process_offline(interleaved, &bst);
        if (get_query_param("denoise") == "1" && state.isolator_is_dpdfnet && state.dpdfnet.is_loaded()) {
            clean_f = state.dpdfnet.denoise(clean_f, static_cast<int>(wav_sr));
        }
        std::vector<int16_t> clean_pcm(clean_f.size());
        for (size_t i = 0; i < clean_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
        }
        std::vector<uint8_t> encoded;
        std::string enc_err;
        if (!llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Wav, clean_pcm, wav_sr, encoded, &enc_err)) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        char bhdr[256];
        std::snprintf(bhdr, sizeof(bhdr),
                      "X-Beamform-Channels: %u\r\nX-Beamform-Angle-Deg: %.1f\r\nX-Beamform-DOA-Deg: %.1f\r\nX-Beamform-Suppression-dB: %.2f\r\nX-Beamform-Ms: %.2f\r\n",
                      wav_ch, bcfg.target_angle_deg, bst.detected_doa_deg, bst.suppression_db, bst.total_ms);
        send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), bhdr);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/dereverb") {
        std::vector<float> samples;
        uint32_t sr = 16000;
        if (!extract_audio_payload(samples, sr) || samples.empty()) {
            const std::string e = "{\"error\":{\"message\":\"POST /v1/audio/dereverb requires a valid WAV/PCM audio file in 'file'\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::dsp::DereverbConfig dcfg = state.dereverb_cfg;
        dcfg.sample_rate = static_cast<int>(sr);
        if (const std::string st_s = get_query_param("strength"); !st_s.empty()) {
            dcfg.strength = std::clamp(std::strtof(st_s.c_str(), nullptr), 0.0f, 1.0f);
        }
        if (const std::string rt_s = get_query_param("rt60"); !rt_s.empty()) {
            dcfg.estimated_rt60_s = std::clamp(std::strtof(rt_s.c_str(), nullptr), 0.15f, 2.0f);
        }
        if (const std::string ls_s = get_query_param("late_suppress"); !ls_s.empty()) {
            dcfg.late_suppress = std::clamp(std::strtof(ls_s.c_str(), nullptr), 0.0f, 0.85f);
        }
        llama_voice::dsp::OnlineDereverberator dr(dcfg);
        llama_voice::dsp::DereverbStats dst{};
        auto clean_f = dr.process_offline(samples, &dst);
        if (get_query_param("denoise") == "1" && state.isolator_is_dpdfnet && state.dpdfnet.is_loaded()) {
            clean_f = state.dpdfnet.denoise(clean_f, static_cast<int>(sr));
        }
        std::vector<int16_t> clean_pcm(clean_f.size());
        for (size_t i = 0; i < clean_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
        }
        std::vector<uint8_t> encoded;
        std::string enc_err;
        if (!llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Wav, clean_pcm, sr, encoded, &enc_err)) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        char dhdr[256];
        std::snprintf(dhdr, sizeof(dhdr),
                      "X-Dereverb-Strength: %.2f\r\nX-Dereverb-RT60: %.2f\r\nX-Dereverb-Suppression-dB: %.2f\r\nX-Dereverb-Avg-Gain-dB: %.2f\r\nX-Dereverb-Ms: %.2f\r\n",
                      dcfg.strength, dcfg.estimated_rt60_s, dst.late_tail_suppression_db, dst.avg_gain_db, dst.total_ms);
        send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), dhdr);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/mmse") {
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::dsp::MmseLsaConfig mcfg;
        mcfg.sample_rate        = static_cast<int>(sr);
        mcfg.max_attenuation_db = state.wake_cfg.dpdfnet_mmse_max_atten_db;
        if (const std::string ma_s = get_query_param("max_atten_db"); !ma_s.empty()) {
            mcfg.max_attenuation_db = std::clamp(std::strtof(ma_s.c_str(), nullptr), -30.0f, 0.0f);
        }
        llama_voice::dsp::MmseLsaDenoiser den(mcfg);
        llama_voice::dsp::MmseLsaStats mst{};
        auto clean_f = den.process_clip_f32(samples, &mst);
        const bool cascade_den = (get_query_param("denoise") == "1" && state.isolator_is_dpdfnet && state.dpdfnet.is_loaded());
        if (cascade_den) {
            clean_f = state.dpdfnet.denoise(clean_f, static_cast<int>(sr));
        }
        std::vector<int16_t> clean_pcm(clean_f.size());
        for (size_t i = 0; i < clean_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(clean_f[i], -1.0f, 1.0f) * 32767.0f));
        }
        std::vector<uint8_t> encoded;
        std::string enc_err;
        if (!llama_voice::io::encode_audio_pcm16(llama_voice::io::AudioFormat::Wav, clean_pcm, sr, encoded, &enc_err)) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const double rtf = mst.process_ms > 1e-6 ? (mst.audio_s / (mst.process_ms * 1e-3)) : 0.0;
        char mhdr[320];
        std::snprintf(mhdr, sizeof(mhdr),
                      "X-Mmse-Suppression-dB: %.2f\r\nX-Mmse-Noise-dBFS: %.1f\r\nX-Mmse-Speech-Preservation: %.3f\r\nX-Mmse-Ms: %.2f\r\nX-Mmse-Rtf: %.1f\r\nX-Mmse-Cascade-Denoise: %d\r\n",
                      mst.avg_suppression_db, mst.est_noise_dbfs, mst.speech_preservation, mst.process_ms, rtf, cascade_den ? 1 : 0);
        send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), mhdr);
        close_socket(fd);
        return;
    }

    if (method == "POST" && (path == "/v1/audio/denoise" || path == "/v1/audio/restore" || path == "/v1/audio/overtone" || path == "/v1/audio/ap-bwe")) {
        const bool is_overtone_ep = (path == "/v1/audio/overtone");
        const bool is_ap_bwe_ep   = (path == "/v1/audio/ap-bwe");
        const bool is_restore_ep  = (path == "/v1/audio/restore");
        auto get_param = [&](const std::string & key) -> std::string {
            const std::string qk = key + "=";
            const size_t qp = query.find(qk);
            if (qp != std::string::npos) {
                size_t qe = query.find('&', qp + qk.size());
                return query.substr(qp + qk.size(), qe == std::string::npos ? std::string::npos : qe - (qp + qk.size()));
            }
            const std::string needle = "name=\"" + key + "\"";
            const size_t mp = body.find(needle);
            if (mp != std::string::npos) {
                const size_t hs = body.find("\r\n\r\n", mp);
                if (hs != std::string::npos) {
                    const size_t vs = hs + 4;
                    const size_t ve = body.find("\r\n--", vs);
                    if (ve != std::string::npos) {
                        std::string v = body.substr(vs, ve - vs);
                        while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
                        return v;
                    }
                }
            }
            return {};
        };
        const std::string req_engine = to_lower_ascii(get_param("engine"));
        const bool want_ap_bwe_ep = is_ap_bwe_ep || (is_restore_ep && (req_engine == "ap_bwe" || req_engine == "ap-bwe" || req_engine == "apbwe")) ||
                                    (is_restore_ep && req_engine.empty() && !state.has_restorer() && !state.has_overtone() && state.has_ap_bwe());
        const bool want_overtone_ep = !want_ap_bwe_ep && (is_overtone_ep || (is_restore_ep && req_engine == "overtone") ||
                                      (is_restore_ep && !state.has_restorer() && state.has_overtone()));

        if (want_ap_bwe_ep) {
            if (!state.has_ap_bwe()) {
                const std::string e = "{\"error\":{\"message\":\"AP-BWE not configured (pass --ap-bwe <ap-bwe.gguf>)\"}}";
                send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            std::vector<float> left, right;
            uint32_t sr = 48000;
            int in_ch = 1;
            const auto raw_span = std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(body.data()), body.size());
            if (!llama_voice::io::decode_wav_stereo_bytes(raw_span, left, right, sr, in_ch)) {
                uint32_t def_sr = 48000;
                const std::string sr_q = get_query_param("sample_rate");
                if (!sr_q.empty()) {
                    try {
                        const int v = std::stoi(sr_q);
                        if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
                    } catch (...) {}
                }
                if (!extract_audio_payload(left, sr, def_sr)) {
                    const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
                    send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                    close_socket(fd);
                    return;
                }
                right = left;
                in_ch = 1;
            }
            const std::string ch_q = to_lower_ascii(get_param("channels"));
            const bool keep_stereo = (ch_q == "stereo") || (ch_q != "mono" && in_ch >= 2);
            const std::string req_denoise = to_lower_ascii(get_param("denoise"));
            const bool pre_denoise = (req_denoise == "1" || req_denoise == "true" || req_denoise == "yes") &&
                                     state.has_isolator() && state.isolator_is_dpdfnet;
            double infer_ms = 0.0;
            if (pre_denoise) {
                llama_voice::DpdfNetStats dst{};
                left = state.dpdfnet.denoise(left, static_cast<int>(sr), state.audio_filter_attn_limit_db, state.audio_filter_natural, &dst);
                infer_ms += dst.total_ms;
                if (keep_stereo) {
                    right = state.dpdfnet.denoise(right, static_cast<int>(sr), state.audio_filter_attn_limit_db, state.audio_filter_natural, &dst);
                    infer_ms += dst.total_ms;
                } else {
                    right = left;
                }
            }
            llama_voice::ApBweOptions bopts;
            const std::string cut_q = get_param("cutoff_hz");
            if (!cut_q.empty()) bopts.cutoff_hz = std::strtof(cut_q.c_str(), nullptr);
            const std::string mix_q = get_param("mix");
            if (!mix_q.empty()) bopts.mix = std::clamp(std::strtof(mix_q.c_str(), nullptr), 0.0f, 1.0f);
            const std::string tilt_q = get_param("tilt_db");
            if (!tilt_q.empty()) bopts.air_tilt_db = std::clamp(std::strtof(tilt_q.c_str(), nullptr), -12.0f, 12.0f);
            bopts.pause_gate = state.ap_bwe_pause_gate;
            const std::string pg_q = to_lower_ascii(get_param("pause_gate"));
            if (pg_q == "1" || pg_q == "true" || pg_q == "yes") bopts.pause_gate = true;
            else if (pg_q == "0" || pg_q == "false" || pg_q == "no") bopts.pause_gate = false;
            const std::string ms_q = to_lower_ascii(get_param("stereo_ms"));
            if (ms_q == "1" || ms_q == "true" || ms_q == "yes") bopts.stereo_mid_side = true;

            llama_voice::ApBweResult bres;
            std::string berr;
            {
                std::lock_guard<std::mutex> lk(state.synth_mu);
                if (!state.ensure_ap_bwe_loaded_locked(&berr)) {
                    const std::string e = "{\"error\":{\"message\":\"failed to load AP-BWE: " + json_escape(berr) + "\"}}";
                    send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                    close_socket(fd);
                    return;
                }
                bres = keep_stereo ? state.ap_bwe.enhance_stereo(left, right, sr, bopts)
                                   : state.ap_bwe.enhance_mono(left, sr, bopts);
                state.maybe_shrink_gpu_scratch_locked();
                const int64_t tnow = ServerState::now_ms();
                state.ap_bwe_last_used_ms.store(tnow);
                state.last_activity_ms.store(tnow);
            }
            if (bres.left_48k.empty()) {
                const std::string e = "{\"error\":{\"message\":\"AP-BWE enhancement produced empty audio\"}}";
                send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            infer_ms += bres.total_ms;
            const int bits = std::max(
                llama_voice::io::parse_wav_bit_depth(get_param("wav_format")),
                llama_voice::io::parse_wav_bit_depth(get_param("response_format")));
            std::vector<uint8_t> encoded;
            if (keep_stereo) {
                encoded = (bits == 24)
                    ? llama_voice::io::encode_wav_stereo_pcm24(bres.left_48k, bres.right_48k, bres.sample_rate)
                    : (bits == 32 ? llama_voice::io::encode_wav_stereo_f32(bres.left_48k, bres.right_48k, bres.sample_rate)
                                  : llama_voice::io::encode_wav_stereo_pcm16(bres.left_48k, bres.right_48k, bres.sample_rate));
            } else if (bits == 24) {
                encoded = llama_voice::io::encode_wav_pcm24(bres.left_48k, bres.sample_rate);
            } else if (bits == 32) {
                encoded = llama_voice::io::encode_wav_f32(bres.left_48k, bres.sample_rate);
            } else {
                std::vector<int16_t> pcm16;
                llama_voice::dsp::StudioFxChain::float_to_pcm16(bres.left_48k, pcm16);
                encoded = llama_voice::io::encode_wav_pcm16(pcm16, bres.sample_rate);
            }
            const double audio_s = static_cast<double>(bres.left_48k.size()) / static_cast<double>(bres.sample_rate);
            const char * eng_lbl = pre_denoise ? "dpdfnet+ap_bwe" : "ap_bwe";
            std::fprintf(stderr, "[HTTP] %s engine=%s sr=%u->%u ch=%d->%d bits=%d cutoff=%.0f Hz audio=%.2fs in %.1f ms (%.2fx RT)\n",
                         path.c_str(), eng_lbl, sr, bres.sample_rate, in_ch, bres.channels, bits, bres.effective_cutoff, audio_s, infer_ms, bres.rtf);
            char bwe_hdr[320];
            std::snprintf(bwe_hdr, sizeof(bwe_hdr),
                          "X-Engine: %s\r\nX-Sample-Rate: %u\r\nX-Channels: %d\r\nX-Wav-Bit-Depth: %d\r\nX-ApBwe-Cutoff-Hz: %.0f\r\nX-ApBwe-Ms: %.1f\r\nX-ApBwe-RTF: %.2f\r\n",
                          eng_lbl, bres.sample_rate, bres.channels, bits, bres.effective_cutoff, infer_ms, bres.rtf);
            send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), bwe_hdr);
            close_socket(fd);
            return;
        }

        if (want_overtone_ep) {
            if (!state.has_overtone()) {
                const std::string e = "{\"error\":{\"message\":\"Overtone not configured (pass --overtone <overtone.gguf>)\"}}";
                send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            // Decode stereo WAV directly when raw audio/wav body is provided; fall back to universal mono decoder.
            std::vector<float> left, right;
            uint32_t sr = 48000;
            int in_ch = 1;
            const auto raw_span = std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(body.data()), body.size());
            if (!llama_voice::io::decode_wav_stereo_bytes(raw_span, left, right, sr, in_ch)) {
                uint32_t def_sr = 48000;
                const std::string sr_q = get_query_param("sample_rate");
                if (!sr_q.empty()) {
                    try {
                        const int v = std::stoi(sr_q);
                        if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
                    } catch (...) {}
                }
                if (!extract_audio_payload(left, sr, def_sr)) {
                    const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
                    send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
                    close_socket(fd);
                    return;
                }
                right = left;
                in_ch = 1;
            }
            const std::string ch_q = to_lower_ascii(get_param("channels"));
            const bool keep_stereo = (ch_q == "stereo") || (ch_q != "mono" && in_ch >= 2);
            const std::string req_denoise = to_lower_ascii(get_param("denoise"));
            const bool pre_denoise = (req_denoise == "1" || req_denoise == "true" || req_denoise == "yes") &&
                                     state.has_isolator() && state.isolator_is_dpdfnet;
            double infer_ms = 0.0;
            if (pre_denoise) {
                llama_voice::DpdfNetStats dst{};
                left = state.dpdfnet.denoise(left, static_cast<int>(sr), state.audio_filter_attn_limit_db, state.audio_filter_natural, &dst);
                infer_ms += dst.total_ms;
                if (keep_stereo) {
                    right = state.dpdfnet.denoise(right, static_cast<int>(sr), state.audio_filter_attn_limit_db, state.audio_filter_natural, &dst);
                    infer_ms += dst.total_ms;
                } else {
                    right = left;
                }
            }
            llama_voice::OvertoneOptions oopts;
            const std::string steps_q = get_param("steps");
            if (!steps_q.empty()) oopts.steps = std::clamp(std::atoi(steps_q.c_str()), 1, 16);
            oopts.pause_gate = state.overtone_pause_gate;
            const std::string pg_q = to_lower_ascii(get_param("pause_gate"));
            if (pg_q == "1" || pg_q == "true" || pg_q == "yes") oopts.pause_gate = true;
            else if (pg_q == "0" || pg_q == "false" || pg_q == "no") oopts.pause_gate = false;
            const std::string seed_q = get_param("seed");
            if (!seed_q.empty()) oopts.seed = static_cast<uint64_t>(std::strtoull(seed_q.c_str(), nullptr, 10));

            llama_voice::OvertoneResult ores;
            std::string oerr;
            {
                std::lock_guard<std::mutex> lk(state.synth_mu);
                if (!state.ensure_overtone_loaded_locked(&oerr)) {
                    const std::string e = "{\"error\":{\"message\":\"failed to load Overtone: " + json_escape(oerr) + "\"}}";
                    send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                    close_socket(fd);
                    return;
                }
                ores = keep_stereo ? state.overtone.enhance_stereo(left, right, sr, oopts)
                                   : state.overtone.enhance_mono(left, sr, oopts);
                state.maybe_shrink_gpu_scratch_locked();
                const int64_t tnow = ServerState::now_ms();
                state.overtone_last_used_ms.store(tnow);
                state.last_activity_ms.store(tnow);
            }
            if (ores.left_48k.empty()) {
                const std::string e = "{\"error\":{\"message\":\"Overtone enhancement produced empty audio\"}}";
                send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            infer_ms += ores.total_ms;
            const int bits = std::max(
                llama_voice::io::parse_wav_bit_depth(get_param("wav_format")),
                llama_voice::io::parse_wav_bit_depth(get_param("response_format")));
            std::vector<uint8_t> encoded;
            if (keep_stereo) {
                encoded = (bits == 24)
                    ? llama_voice::io::encode_wav_stereo_pcm24(ores.left_48k, ores.right_48k, ores.sample_rate)
                    : (bits == 32 ? llama_voice::io::encode_wav_stereo_f32(ores.left_48k, ores.right_48k, ores.sample_rate)
                                  : llama_voice::io::encode_wav_stereo_pcm16(ores.left_48k, ores.right_48k, ores.sample_rate));
            } else if (bits == 24) {
                encoded = llama_voice::io::encode_wav_pcm24(ores.left_48k, ores.sample_rate);
            } else if (bits == 32) {
                encoded = llama_voice::io::encode_wav_f32(ores.left_48k, ores.sample_rate);
            } else {
                std::vector<int16_t> pcm16;
                llama_voice::dsp::StudioFxChain::float_to_pcm16(ores.left_48k, pcm16);
                encoded = llama_voice::io::encode_wav_pcm16(pcm16, ores.sample_rate);
            }
            const double audio_s = static_cast<double>(ores.left_48k.size()) / static_cast<double>(ores.sample_rate);
            const char * eng_lbl = pre_denoise ? "dpdfnet+overtone" : "overtone";
            std::fprintf(stderr, "[HTTP] %s engine=%s sr=%u->%u ch=%d->%d bits=%d audio=%.2fs in %.1f ms (%.2fx RT)\n",
                         path.c_str(), eng_lbl, sr, ores.sample_rate, in_ch, ores.channels, bits, audio_s, infer_ms, ores.rtf);
            char ov_hdr[256];
            std::snprintf(ov_hdr, sizeof(ov_hdr),
                          "X-Engine: %s\r\nX-Sample-Rate: %u\r\nX-Channels: %d\r\nX-Wav-Bit-Depth: %d\r\nX-Overtone-Ms: %.1f\r\nX-Overtone-RTF: %.2f\r\n",
                          eng_lbl, ores.sample_rate, ores.channels, bits, infer_ms, ores.rtf);
            send_http_response(fd, 200, "OK", "audio/wav", reinterpret_cast<const char *>(encoded.data()), encoded.size(), ov_hdr);
            close_socket(fd);
            return;
        }

        if (!state.has_isolator() && !(is_restore_ep && state.has_restorer())) {
            const std::string e = "{\"error\":{\"message\":\"Audio denoiser/restorer not configured (pass --audio-filter-model, --restorer, --overtone, or --ap-bwe)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid audio payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const std::string req_fmt = get_param("response_format");
        const std::string out_fmt = req_fmt.empty() ? "wav" : req_fmt;
        const std::string req_blend = get_param("blend");
        const float blend = req_blend.empty() ? 1.0f : std::clamp(std::strtof(req_blend.c_str(), nullptr), 0.0f, 1.0f);
        const std::string req_attn = get_param("attn_limit_db");
        const float attn_db = req_attn.empty() ? state.audio_filter_attn_limit_db : std::strtof(req_attn.c_str(), nullptr);
        llama_voice::DpdfNetNaturalOptions nat_opt = state.audio_filter_natural;
        const std::string req_nat = get_param("natural");
        if (req_nat == "1" || req_nat == "true" || req_nat == "yes") nat_opt.enabled = true;
        else if (req_nat == "0" || req_nat == "false" || req_nat == "no") nat_opt.enabled = false;
        const std::string req_floor = get_param("natural_floor_db");
        if (!req_floor.empty()) {
            nat_opt.enabled = true;
            nat_opt.comfort_floor_db = std::strtof(req_floor.c_str(), nullptr);
        }

        const std::string req_mode = get_param("mode");
        const bool want_restore = (is_restore_ep || req_mode == "restore" || req_mode == "upscale") && state.has_restorer();
        const bool skip_denoise = (req_mode == "upscale") || !state.has_isolator();
        const std::string req_cut = get_param("cutoff_hz");
        const float rest_cut = req_cut.empty() ? state.restorer_cutoff_hz : std::strtof(req_cut.c_str(), nullptr);

        std::vector<int16_t> clean_pcm;
        double infer_ms = 0.0;
        uint32_t out_sr = sr;
        const double audio_s = static_cast<double>(samples.size()) / static_cast<double>(std::max<uint32_t>(1, sr));
        std::vector<float> stage_f = samples;
        if (!skip_denoise && state.isolator_is_dpdfnet) {
            llama_voice::DpdfNetStats dst{};
            float eff_attn_db = attn_db;
            if (eff_attn_db < 0.0f && blend < 0.999f) {
                const float alpha = std::clamp(1.0f - blend, 1e-4f, 1.0f);
                eff_attn_db = -20.0f * std::log10(alpha);
            }
            stage_f = state.dpdfnet.denoise(samples, static_cast<int>(sr), eff_attn_db, nat_opt, &dst);
            infer_ms += dst.total_ms;
        } else if (!skip_denoise && state.has_isolator()) {
            std::lock_guard<std::mutex> lk(state.synth_mu);
            std::string err;
            if (!state.ensure_isolator_loaded_locked(&err)) {
                const std::string e = "{\"error\":{\"message\":\"failed to load voice_isolator: " + json_escape(err) + "\"}}";
                send_http_response(fd, 500, "Internal Server Error", "application/json", e.data(), e.size());
                close_socket(fd);
                return;
            }
            std::vector<int16_t> in_pcm(samples.size());
            for (size_t i = 0; i < samples.size(); ++i) {
                in_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(samples[i], -1.0f, 1.0f) * 32767.0f));
            }
            llama_voice::VoiceIsolatorStats ist{};
            auto iso_pcm = state.voice_isolator.isolate_pcm16(in_pcm, static_cast<int>(sr), blend, &ist);
            stage_f.resize(iso_pcm.size());
            for (size_t i = 0; i < iso_pcm.size(); ++i) stage_f[i] = static_cast<float>(iso_pcm[i]) / 32768.0f;
            infer_ms += ist.total_ms;
            state.last_activity_ms.store(ServerState::now_ms());
        }

        if (want_restore) {
            llama_voice::SpeechRestoreOptions ropts;
            ropts.lr_cutoff_hz = rest_cut;
            llama_voice::SpeechRestoreResult rres;
            {
                std::lock_guard<std::mutex> lk(state.synth_mu);
                rres = state.restorer.restore(stage_f, out_sr, ropts);
            }
            stage_f  = std::move(rres.audio_48k);
            out_sr   = rres.sample_rate;
            infer_ms += rres.total_ms;
        }

        clean_pcm.resize(stage_f.size());
        for (size_t i = 0; i < stage_f.size(); ++i) {
            clean_pcm[i] = static_cast<int16_t>(std::lrintf(std::clamp(stage_f[i], -1.0f, 1.0f) * 32767.0f));
        }

        const auto afmt = llama_voice::io::parse_audio_format(out_fmt);
        const auto use_fmt = (afmt == llama_voice::io::AudioFormat::Unknown) ? llama_voice::io::AudioFormat::Wav : afmt;
        std::vector<uint8_t> encoded;
        std::string enc_err;
        if (!llama_voice::io::encode_audio_pcm16(use_fmt, clean_pcm, out_sr, encoded, &enc_err)) {
            const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        const char * mime = llama_voice::io::audio_format_mime(use_fmt);
        const char * den_eng = want_restore
            ? (skip_denoise ? "lavasr_v2" : "dpdfnet+lavasr_v2")
            : (state.isolator_is_dpdfnet ? "dpdfnet" : "voice_isolator");
        std::fprintf(stderr, "[HTTP] %s engine=%s sr=%u->%u fmt=%s audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                     path.c_str(), den_eng, sr, out_sr, out_fmt.c_str(), audio_s, infer_ms,
                     (infer_ms / 1000.0) / std::max(1e-6, audio_s));
        char den_hdr[160];
        std::snprintf(den_hdr, sizeof(den_hdr), "X-Engine: %s\r\nX-Denoise-Ms: %.1f\r\n", den_eng, infer_ms);
        send_http_response(fd, 200, "OK", mime, reinterpret_cast<const char *>(encoded.data()), encoded.size(), den_hdr);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/transcriptions") {
        if (!state.has_stt()) {
            const std::string e = "{\"error\":{\"message\":\"STT model not configured (pass --stt <moonshine.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        uint32_t def_sr = 16000;
        const std::string sr_q = get_query_param("sample_rate");
        if (!sr_q.empty()) {
            try {
                const int v = std::stoi(sr_q);
                if (v >= 8000 && v <= 48000) def_sr = static_cast<uint32_t>(v);
            } catch (...) {}
        }
        std::vector<float> samples;
        uint32_t sr = def_sr;
        if (!extract_audio_payload(samples, sr, def_sr)) {
            const std::string e = "{\"error\":{\"message\":\"invalid WAV or PCM16 payload\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        // Extract optional multipart or query-string parameters (response_format, language)
        auto get_param = [&](const std::string & key) -> std::string {
            const std::string qk = key + "=";
            const size_t qp = query.find(qk);
            if (qp != std::string::npos) {
                size_t qe = query.find('&', qp + qk.size());
                return query.substr(qp + qk.size(), qe == std::string::npos ? std::string::npos : qe - (qp + qk.size()));
            }
            const std::string needle = "name=\"" + key + "\"";
            const size_t mp = body.find(needle);
            if (mp != std::string::npos) {
                const size_t hs = body.find("\r\n\r\n", mp);
                if (hs != std::string::npos) {
                    const size_t vs = hs + 4;
                    size_t ve = body.find("\r\n--", vs);
                    if (ve != std::string::npos) {
                        std::string v = body.substr(vs, ve - vs);
                        while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
                        return v;
                    }
                }
            }
            return {};
        };
        const std::string resp_fmt = get_param("response_format");
        const std::string req_lang = get_param("language");
        const std::string req_diar = get_param("diarize");
        const bool want_diar = state.has_speaker_id() && (req_diar == "1" || req_diar == "true");
        const bool want_ts = want_diar || (resp_fmt == "srt" || resp_fmt == "vtt" || resp_fmt == "verbose_json" ||
                              body.find("timestamp_granularities") != std::string::npos);

        const std::string req_denoise = get_param("denoise");
        const bool want_adaptive_denoise = state.isolator_is_dpdfnet && state.dpdfnet.is_loaded() &&
            (state.audio_filter_adaptive || req_denoise == "adaptive" || req_denoise == "1" || req_denoise == "true") &&
            req_denoise != "0" && req_denoise != "false";
        const char * filter_mode = "off";
        std::vector<float> stt_samples_buf;
        std::span<const float> stt_in = samples;
        if (want_adaptive_denoise && samples.size() >= 4800) {
            // Pure-physics broadband SNR estimate -> select empirically optimal DPDFNet8 STFT floor:
            //   >= 15 dB (clean room): bypass (0 ms latency, zero consonant softening)
            //    5..15 dB (moderate):  6 dB STFT floor (blend=0.50 sweet spot)
            //    < 5 dB (harsh fan):   12 dB STFT floor + SpeechGatedAgc (-10.5% WER at -6 dB fan!)
            std::vector<float> snr_16k;
            std::span<const float> snr_span = samples;
            if (sr != 16000 && sr > 0) {
                const size_t n16 = std::max<size_t>(1, static_cast<size_t>((static_cast<uint64_t>(samples.size()) * 16000ULL) / sr));
                snr_16k.resize(n16);
                for (size_t i = 0; i < n16; ++i) {
                    const double pos = (static_cast<double>(i) * static_cast<double>(sr)) / 16000.0;
                    const size_t i0 = std::min(samples.size() - 1, static_cast<size_t>(pos));
                    const size_t i1 = std::min(samples.size() - 1, i0 + 1);
                    const double fr = pos - static_cast<double>(i0);
                    snr_16k[i] = static_cast<float>(samples[i0] * (1.0 - fr) + samples[i1] * fr);
                }
                snr_span = snr_16k;
            }
            const float clip_snr = estimate_clip_snr_db(snr_span);
            if (clip_snr >= 15.0f) {
                filter_mode = "clean";
            } else if (clip_snr >= 5.0f) {
                stt_samples_buf = state.dpdfnet.denoise(samples, static_cast<int>(sr), /*attn_limit_db=*/6.0f);
                if (!stt_samples_buf.empty()) {
                    stt_in = stt_samples_buf;
                    filter_mode = "adaptive-6db";
                }
            } else {
                stt_samples_buf = state.dpdfnet.denoise(samples, static_cast<int>(sr), /*attn_limit_db=*/12.0f);
                if (!stt_samples_buf.empty()) {
                    if (sr == 16000) apply_stage2_agc(stt_samples_buf);
                    stt_in = stt_samples_buf;
                    filter_mode = "adaptive-12db";
                }
            }
        }

        const std::string req_keyterms = get_param("keyterms");
        const std::string req_hotwords = get_param("hotwords");
        const std::string req_prompt   = !req_keyterms.empty() ? req_keyterms
                                       : (!req_hotwords.empty() ? req_hotwords : get_param("prompt"));
        const std::string req_dmode    = get_param("dictation_mode");
        const std::string req_clean    = get_param("clean");
        const std::string req_wts      = get_param("word_timestamps");
        const std::string req_beam     = get_param("beam_size");
        const std::string req_boost    = get_param("hotword_boost");
        const std::string req_snap     = get_param("phonetic_snap");

        ServerState::DetailedTranscribeReq dreq;
        dreq.language             = req_lang;
        dreq.want_timestamps      = want_ts;
        dreq.want_word_timestamps = (req_wts == "1" || req_wts == "true") ||
                                    (body.find("timestamp_granularities") != std::string::npos && body.find("word") != std::string::npos);
        if (req_dmode == "clean" || req_clean == "1" || req_clean == "true") dreq.clean_mode_override = 1;
        else if (req_dmode == "verbatim" || req_clean == "0" || req_clean == "false") dreq.clean_mode_override = 0;
        if (!req_beam.empty()) dreq.beam_size_override = std::clamp(std::atoi(req_beam.c_str()), 1, 6);
        if (!req_boost.empty()) dreq.hotword_boost_ov = std::strtof(req_boost.c_str(), nullptr);
        if (req_snap == "0" || req_snap == "false") dreq.phonetic_snap = false;
        dreq.prompt_hotwords = url_decode(req_prompt);

        std::vector<llama_voice::CohereAsrWord> out_words;
        auto res = state.transcribe_detailed_locked(stt_in, sr, req_lang, want_ts, dreq.prompt_hotwords, &dreq, &out_words);
        llama_voice::SpeakerMatch spk_match{"unknown", 0.0f, 0.0f, {}, -1.0f};
        bool spk_ok = false;
        if (!want_diar && state.has_enrolled_speakers() && !res.text.empty()) {
            spk_ok = state.identify_utterance_speaker_locked(stt_in, sr, spk_match);
        }
        const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);
        const float conf = llama_voice::confidence_from_avg_logprob(res.avg_logprob);
        const std::string req_risk_tier = get_param("risk_tier");
        llama_voice::RiskTier parsed_risk_tier = llama_voice::RiskTier::Reversible;
        const bool has_risk_tier = !req_risk_tier.empty() && llama_voice::parse_risk_tier(req_risk_tier, parsed_risk_tier);
        char xhdr[512];
        if (spk_ok) {
            std::snprintf(xhdr, sizeof(xhdr),
                          "X-Transcribe-Ms: %.2f\r\nX-Audio-Seconds: %.3f\r\nX-RTF: %.4f\r\nX-Avg-Logprob: %.4f\r\nX-Confidence: %.4f\r\nX-Audio-Filter-Mode: %s\r\nX-Speaker: %s\r\nX-Speaker-Score: %.4f\r\n",
                          res.total_ms, res.audio_s, rtf, res.avg_logprob, conf, filter_mode, spk_match.name.c_str(), spk_match.score);
        } else {
            std::snprintf(xhdr, sizeof(xhdr),
                          "X-Transcribe-Ms: %.2f\r\nX-Audio-Seconds: %.3f\r\nX-RTF: %.4f\r\nX-Avg-Logprob: %.4f\r\nX-Confidence: %.4f\r\nX-Audio-Filter-Mode: %s\r\n",
                          res.total_ms, res.audio_s, rtf, res.avg_logprob, conf, filter_mode);
        }
        if (want_diar) {
            std::vector<std::tuple<double, double, std::string>> raw_segs;
            if (!res.segments.empty()) {
                for (const auto & sg : res.segments) raw_segs.emplace_back(sg.start_s, sg.end_s, sg.text);
            } else {
                raw_segs.emplace_back(0.0, res.audio_s, res.text);
            }
            auto dsegs = llama_voice::merge_adjacent_same_speaker(state.diarize_locked(samples, sr, raw_segs));
            if (resp_fmt == "srt" || resp_fmt == "vtt") {
                std::vector<llama_voice::WhisperSegment> wsegs;
                wsegs.reserve(dsegs.size());
                for (const auto & ds : dsegs) {
                    llama_voice::WhisperSegment ws;
                    ws.start_s = ds.start_s;
                    ws.end_s   = ds.end_s;
                    ws.text    = ds.speaker + ": " + ds.text;
                    wsegs.push_back(std::move(ws));
                }
                const std::string s = (resp_fmt == "srt")
                    ? llama_voice::WhisperSttModel::format_srt(wsegs)
                    : llama_voice::WhisperSttModel::format_vtt(wsegs);
                send_http_response(fd, 200, "OK",
                                   resp_fmt == "vtt" ? "text/vtt; charset=utf-8" : "text/plain; charset=utf-8",
                                   s.data(), s.size(), xhdr);
            } else if (resp_fmt == "text") {
                std::ostringstream ts;
                for (const auto & ds : dsegs) {
                    char line_buf[96];
                    std::snprintf(line_buf, sizeof(line_buf), "[%.2f -> %.2f] ", ds.start_s, ds.end_s);
                    ts << line_buf << ds.speaker << ": " << ds.text << "\n";
                }
                const std::string s = ts.str();
                send_http_response(fd, 200, "OK", "text/plain; charset=utf-8", s.data(), s.size(), xhdr);
            } else {
                std::ostringstream js;
                js << "{\"text\":\"" << json_escape(res.text) << "\",\"duration\":" << res.audio_s << ",\"segments\":[";
                for (size_t i = 0; i < dsegs.size(); ++i) {
                    if (i) js << ",";
                    js << "{\"start\":" << dsegs[i].start_s << ",\"end\":" << dsegs[i].end_s
                       << ",\"speaker\":\"" << json_escape(dsegs[i].speaker)
                       << "\",\"score\":" << dsegs[i].score
                       << ",\"text\":\"" << json_escape(dsegs[i].text) << "\"}";
                }
                js << "]}";
                const std::string s = js.str();
                send_http_response(fd, 200, "OK", "application/json", s.data(), s.size(), xhdr);
            }
        } else if (resp_fmt == "text") {
            send_http_response(fd, 200, "OK", "text/plain; charset=utf-8", res.text.data(), res.text.size(), xhdr);
        } else if (resp_fmt == "srt") {
            const std::string s = llama_voice::WhisperSttModel::format_srt(res.segments);
            send_http_response(fd, 200, "OK", "text/plain; charset=utf-8", s.data(), s.size(), xhdr);
        } else if (resp_fmt == "vtt") {
            const std::string s = llama_voice::WhisperSttModel::format_vtt(res.segments);
            send_http_response(fd, 200, "OK", "text/vtt; charset=utf-8", s.data(), s.size(), xhdr);
        } else if (resp_fmt == "verbose_json") {
            std::string s = llama_voice::WhisperSttModel::format_verbose_json(res, req_lang.empty() ? state.stt_lang : req_lang);
            if (!out_words.empty() && !s.empty() && s.back() == '}') {
                s.pop_back();
                std::ostringstream ws;
                ws << ",\"words\":[";
                for (size_t wi = 0; wi < out_words.size(); ++wi) {
                    if (wi) ws << ",";
                    ws << "{\"word\":\"" << json_escape(out_words[wi].word)
                       << "\",\"start\":" << out_words[wi].start_s
                       << ",\"end\":" << out_words[wi].end_s << "}";
                }
                ws << "]}";
                s += ws.str();
            }
            send_http_response(fd, 200, "OK", "application/json", s.data(), s.size(), xhdr);
        } else {
            std::ostringstream js;
            js << "{\"text\":\"" << json_escape(res.text)
               << "\",\"elapsed_ms\":" << res.total_ms
               << ",\"avg_logprob\":" << res.avg_logprob
               << ",\"confidence\":" << conf;
            if (has_risk_tier) {
                const auto gd = llama_voice::evaluate_risk_gate(res.avg_logprob, parsed_risk_tier);
                js << ",\"risk_gate\":{\"tier\":\"" << llama_voice::risk_tier_name(gd.tier)
                   << "\",\"allowed\":" << (gd.allowed ? "true" : "false")
                   << ",\"confidence\":" << gd.confidence
                   << ",\"threshold\":" << gd.threshold
                   << ",\"reason\":\"" << gd.reason << "\"}";
            }
            if (!out_words.empty()) {
                js << ",\"words\":[";
                for (size_t wi = 0; wi < out_words.size(); ++wi) {
                    if (wi) js << ",";
                    js << "{\"word\":\"" << json_escape(out_words[wi].word)
                       << "\",\"start\":" << out_words[wi].start_s
                       << ",\"end\":" << out_words[wi].end_s << "}";
                }
                js << "]";
            }
            if (state.has_enrolled_speakers()) {
                js << ",\"speaker\":\"" << json_escape(spk_match.name) << "\",\"speaker_score\":" << spk_match.score;
            }
            js << "}";
            const std::string out_json = js.str();
            send_http_response(fd, 200, "OK", "application/json", out_json.data(), out_json.size(), xhdr);
        }
        std::fprintf(stderr, "[HTTP] /v1/audio/transcriptions fmt=%s audio=%.2fs in %.1f ms (RTF=%.4f, %zu seg) -> %s\n",
                     resp_fmt.empty() ? "json" : resp_fmt.c_str(), res.audio_s, res.total_ms, rtf, res.segments.size(), res.text.c_str());
        close_socket(fd);
        return;
    }

    // Batched multi-file STT endpoint: POST /v1/batches/transcriptions (JSON list or indexed SSE)
    if (method == "POST" && path == "/v1/batches/transcriptions") {
        if (!state.has_stt()) {
            const std::string e = "{\"error\":{\"message\":\"STT model not configured (pass --stt <model.gguf>)\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        struct UploadedPart {
            std::string        filename;
            std::vector<float> samples;
            uint32_t           sr = 16000;
            std::string        decode_err;
        };
        std::vector<UploadedPart> parts;
        std::unordered_map<std::string, std::string> form_fields;

        const size_t bpos = content_type.find("boundary=");
        if (bpos != std::string::npos) {
            std::string boundary = content_type.substr(bpos + 9);
            while (!boundary.empty() && (boundary.front() == '"' || boundary.front() == ' ')) boundary.erase(boundary.begin());
            while (!boundary.empty() && (boundary.back() == '"' || boundary.back() == ';' || boundary.back() == '\r' || boundary.back() == ' ')) boundary.pop_back();
            const std::string delim = "--" + boundary;
            size_t p = body.find(delim);
            while (p != std::string::npos && parts.size() < 256) {
                const size_t part_hdr = p + delim.size();
                if (part_hdr + 2 <= body.size() && body.compare(part_hdr, 2, "--") == 0) break;
                const size_t ph_end = body.find("\r\n\r\n", part_hdr);
                if (ph_end == std::string::npos) break;
                const std::string phdr = body.substr(part_hdr, ph_end - part_hdr);
                const size_t data_start = ph_end + 4;
                const size_t next_p = body.find("\r\n" + delim, data_start);
                if (next_p == std::string::npos) break;

                auto extract_attr = [&](const std::string & attr) -> std::string {
                    const std::string k = attr + "=\"";
                    const size_t ap = phdr.find(k);
                    if (ap == std::string::npos) return {};
                    const size_t ae = phdr.find('"', ap + k.size());
                    if (ae == std::string::npos) return {};
                    return phdr.substr(ap + k.size(), ae - (ap + k.size()));
                };
                const std::string pname = extract_attr("name");
                const std::string fname = extract_attr("filename");
                const bool is_audio_part = (pname == "file" || pname == "files" || pname == "file[]" ||
                                            pname == "files[]" || pname == "audio" || !fname.empty());
                if (is_audio_part) {
                    UploadedPart up;
                    up.filename = fname.empty() ? ("item_" + std::to_string(parts.size())) : fname;
                    std::span<const uint8_t> ab(
                        reinterpret_cast<const uint8_t *>(body.data() + data_start), next_p - data_start);
                    if (!llama_voice::io::decode_audio_bytes(ab, up.samples, up.sr)) {
                        if (ab.size() >= 2 && (ab.size() % 2 == 0) && ab.size() > 64) {
                            const size_t n = ab.size() / 2;
                            up.samples.resize(n);
                            const int16_t * p16 = reinterpret_cast<const int16_t *>(ab.data());
                            for (size_t i = 0; i < n; ++i) up.samples[i] = static_cast<float>(p16[i]) / 32768.0f;
                            up.sr = 16000;
                        } else {
                            up.decode_err = "invalid or unsupported audio payload";
                        }
                    }
                    parts.push_back(std::move(up));
                } else if (!pname.empty()) {
                    std::string v = body.substr(data_start, next_p - data_start);
                    while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
                    form_fields[pname] = std::move(v);
                }
                p = next_p + 2;
            }
        } else if (!body.empty()) {
            UploadedPart up;
            up.filename = "item_0";
            std::span<const uint8_t> ab(reinterpret_cast<const uint8_t *>(body.data()), body.size());
            if (!llama_voice::io::decode_audio_bytes(ab, up.samples, up.sr)) {
                up.decode_err = "invalid or unsupported audio payload";
            }
            parts.push_back(std::move(up));
        }

        if (parts.empty()) {
            const std::string e = "{\"error\":{\"message\":\"no audio files provided (send multipart form fields named file or files)\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        auto get_bparam = [&](const std::string & key) -> std::string {
            const std::string qv = get_query_param(key);
            if (!qv.empty()) return qv;
            auto it = form_fields.find(key);
            return (it != form_fields.end()) ? it->second : std::string{};
        };

        const std::string req_lang   = get_bparam("language");
        const std::string req_bsz    = get_bparam("batch_size");
        const std::string req_stream = get_bparam("stream");
        const std::string resp_fmt   = get_bparam("response_format");
        const std::string req_dmode  = get_bparam("dictation_mode");
        const std::string req_clean  = get_bparam("clean");
        const std::string req_wts    = get_bparam("word_timestamps");
        const std::string req_beam   = get_bparam("beam_size");
        const std::string req_boost  = get_bparam("hotword_boost");
        const std::string req_snap   = get_bparam("phonetic_snap");
        const std::string req_prompt = !get_bparam("keyterms").empty() ? get_bparam("keyterms")
                                     : (!get_bparam("hotwords").empty() ? get_bparam("hotwords") : get_bparam("prompt"));

        const int batch_sz = req_bsz.empty() ? 4 : std::clamp(std::atoi(req_bsz.c_str()), 1, 8);
        const bool want_sse = (accept_hdr.find("text/event-stream") != std::string::npos) ||
                              (req_stream == "1" || req_stream == "true") ||
                              (resp_fmt == "sse");

        ServerState::DetailedTranscribeReq dreq;
        dreq.language             = req_lang;
        dreq.want_word_timestamps = (req_wts == "1" || req_wts == "true");
        dreq.want_timestamps      = dreq.want_word_timestamps;
        if (req_dmode == "clean" || req_clean == "1" || req_clean == "true") dreq.clean_mode_override = 1;
        else if (req_dmode == "verbatim" || req_clean == "0" || req_clean == "false") dreq.clean_mode_override = 0;
        if (!req_beam.empty()) dreq.beam_size_override = std::clamp(std::atoi(req_beam.c_str()), 1, 6);
        if (!req_boost.empty()) dreq.hotword_boost_ov = std::strtof(req_boost.c_str(), nullptr);
        if (req_snap == "0" || req_snap == "false") dreq.phonetic_snap = false;
        dreq.prompt_hotwords = req_prompt;

        auto format_item_json = [&](size_t idx, const UploadedPart & up, const ServerState::BatchAudioOut & bo) -> std::string {
            std::ostringstream os;
            os << "{\"index\":" << idx
               << ",\"filename\":\"" << json_escape(up.filename) << "\"";
            if (!up.decode_err.empty()) {
                os << ",\"error\":\"" << json_escape(up.decode_err) << "\",\"text\":\"\",\"audio_s\":0,\"total_ms\":0}";
                return os.str();
            }
            os << ",\"text\":\"" << json_escape(bo.text) << "\""
               << ",\"audio_s\":" << bo.audio_s
               << ",\"total_ms\":" << bo.total_ms;
            if (!bo.words.empty()) {
                os << ",\"words\":[";
                for (size_t wi = 0; wi < bo.words.size(); ++wi) {
                    if (wi) os << ",";
                    os << "{\"word\":\"" << json_escape(bo.words[wi].word)
                       << "\",\"start\":" << bo.words[wi].start_s
                       << ",\"end\":" << bo.words[wi].end_s << "}";
                }
                os << "]";
            }
            os << "}";
            return os.str();
        };

        const char * eng_name = state.stt_is_cohere ? "cohere_asr_v2" : (state.stt_is_whisper ? "whisper" : "moonshine");
        const auto t_batch0 = std::chrono::steady_clock::now();

        if (want_sse) {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            send_all(fd, hdr.data(), hdr.size());
        }

        std::vector<size_t> valid_map;
        std::vector<ServerState::BatchAudioIn> valid_in;
        valid_map.reserve(parts.size());
        valid_in.reserve(parts.size());
        std::vector<ServerState::BatchAudioOut> all_outs(parts.size());

        for (size_t i = 0; i < parts.size(); ++i) {
            if (!parts[i].decode_err.empty()) {
                if (want_sse) {
                    const std::string ev = "event: item\ndata: " + format_item_json(i, parts[i], all_outs[i]) + "\n\n";
                    send_all(fd, ev.data(), ev.size());
                }
                continue;
            }
            valid_map.push_back(i);
            valid_in.push_back({parts[i].samples, parts[i].sr});
        }

        double total_audio_s = 0.0;
        if (!valid_in.empty()) {
            auto batch_outs = state.transcribe_batch_locked(
                valid_in, dreq, batch_sz,
                [&](size_t vi, const ServerState::BatchAudioOut & bo) {
                    const size_t oi = valid_map[vi];
                    all_outs[oi] = bo;
                    if (want_sse) {
                        const std::string ev = "event: item\ndata: " + format_item_json(oi, parts[oi], bo) + "\n\n";
                        send_all(fd, ev.data(), ev.size());
                    }
                });
            for (size_t vi = 0; vi < valid_map.size(); ++vi) {
                all_outs[valid_map[vi]] = std::move(batch_outs[vi]);
                total_audio_s += all_outs[valid_map[vi]].audio_s;
            }
        }

        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_batch0).count();
        const double speed_rt = (wall_ms > 1e-6) ? (total_audio_s / (wall_ms / 1000.0)) : 0.0;

        if (want_sse) {
            std::ostringstream dn;
            dn << "event: done\ndata: {\"object\":\"list\",\"engine\":\"" << eng_name
               << "\",\"count\":" << parts.size()
               << ",\"batch_size\":" << batch_sz
               << ",\"audio_s\":" << total_audio_s
               << ",\"total_ms\":" << wall_ms
               << ",\"speed_realtime\":" << speed_rt << "}\n\n";
            const std::string ds = dn.str();
            send_all(fd, ds.data(), ds.size());
        } else {
            std::ostringstream js;
            js << "{\"object\":\"list\",\"engine\":\"" << eng_name
               << "\",\"count\":" << parts.size()
               << ",\"batch_size\":" << batch_sz
               << ",\"audio_s\":" << total_audio_s
               << ",\"total_ms\":" << wall_ms
               << ",\"speed_realtime\":" << speed_rt
               << ",\"results\":[";
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i) js << ",";
                js << format_item_json(i, parts[i], all_outs[i]);
            }
            js << "]}";
            const std::string out_json = js.str();
            char xhdr[256];
            std::snprintf(xhdr, sizeof(xhdr),
                          "X-Transcribe-Ms: %.2f\r\nX-Batch-Count: %zu\r\nX-Audio-Seconds: %.3f\r\nX-Speed-Realtime: %.2f\r\n",
                          wall_ms, parts.size(), total_audio_s, speed_rt);
            send_http_response(fd, 200, "OK", "application/json", out_json.data(), out_json.size(), xhdr);
        }
        std::fprintf(stderr, "[HTTP] /v1/batches/transcriptions count=%zu batch=%d mode=%s audio=%.2fs in %.1f ms (%.1fx RT)\n",
                     parts.size(), batch_sz, want_sse ? "sse" : "json", total_audio_s, wall_ms, speed_rt);
        close_socket(fd);
        return;
    }

    if (method == "POST" && path == "/v1/audio/speech") {
        if (!state.has_tts()) {
            const std::string e = "{\"error\":{\"message\":\"TTS model not configured\"}}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        std::string input_text, voice_name, model_name, resp_fmt = "wav";
        if (!json_get_string(body, "input", input_text) || input_text.empty()) {
            const std::string e = "{\"error\":{\"message\":\"missing 'input' text\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        (void) json_get_string(body, "voice", voice_name);
        (void) json_get_string(body, "model", model_name);
        (void) json_get_string(body, "response_format", resp_fmt);
        std::string wav_fmt;
        (void) json_get_string(body, "wav_format", wav_fmt);
        const int wav_bits = std::max(
            llama_voice::io::parse_wav_bit_depth(resp_fmt),
            llama_voice::io::parse_wav_bit_depth(wav_fmt));
        if (state.has_kokoro() && !voice_name.empty() && !state.has_reverb_voice(voice_name) &&
            !(state.has_kale() && state.kale.has_voice(voice_name))) {
            const std::string_view alias = llama_voice::resolve_voice_preset_alias(voice_name);
            if (!alias.empty()) voice_name = std::string(alias);
        }
        bool want_stream = false;
        (void) json_get_bool(body, "stream", want_stream);
        bool want_overtone_finish = state.tts_overtone_enabled;
        (void) json_get_bool(body, "overtone", want_overtone_finish);
        bool want_ap_bwe_finish = state.tts_ap_bwe_enabled;
        (void) json_get_bool(body, "ap_bwe", want_ap_bwe_finish);

        auto send_encoded_speech = [&](const char * engine_name,
                                       std::span<const float> audio_f32,
                                       std::span<const int16_t> pcm16,
                                       uint32_t sr,
                                       double total_ms,
                                       double audio_s,
                                       double rtf) {
            std::vector<float> ov_f32;
            std::vector<int16_t> ov_pcm16;
            std::string eff_engine = engine_name;
            if (want_overtone_finish && state.has_overtone() && !audio_f32.empty()) {
                llama_voice::OvertoneResult ores;
                {
                    std::lock_guard<std::mutex> lk(state.synth_mu);
                    std::string oerr;
                    if (state.ensure_overtone_loaded_locked(&oerr)) {
                        llama_voice::OvertoneOptions oopts;
                        oopts.pause_gate = state.overtone_pause_gate;
                        ores = state.overtone.enhance_mono(audio_f32, sr, oopts);
                        state.maybe_shrink_gpu_scratch_locked();
                        const int64_t tnow = ServerState::now_ms();
                        state.overtone_last_used_ms.store(tnow);
                        state.last_activity_ms.store(tnow);
                    }
                }
                if (!ores.left_48k.empty()) {
                    ov_f32 = std::move(ores.left_48k);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(ov_f32, ov_pcm16);
                    audio_f32 = ov_f32;
                    pcm16     = ov_pcm16;
                    sr        = ores.sample_rate;
                    total_ms += ores.total_ms;
                    audio_s   = static_cast<double>(ov_f32.size()) / static_cast<double>(sr);
                    rtf       = (total_ms / 1000.0) / std::max(1e-6, audio_s);
                    eff_engine += "+overtone";
                }
            } else if (want_ap_bwe_finish && state.has_ap_bwe() && !audio_f32.empty()) {
                llama_voice::ApBweResult bres;
                {
                    std::lock_guard<std::mutex> lk(state.synth_mu);
                    std::string berr;
                    if (state.ensure_ap_bwe_loaded_locked(&berr)) {
                        llama_voice::ApBweOptions bopts;
                        bopts.pause_gate = state.ap_bwe_pause_gate;
                        bres = state.ap_bwe.enhance_mono(audio_f32, sr, bopts);
                        state.maybe_shrink_gpu_scratch_locked();
                        const int64_t tnow = ServerState::now_ms();
                        state.ap_bwe_last_used_ms.store(tnow);
                        state.last_activity_ms.store(tnow);
                    }
                }
                if (!bres.left_48k.empty()) {
                    ov_f32 = std::move(bres.left_48k);
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(ov_f32, ov_pcm16);
                    audio_f32 = ov_f32;
                    pcm16     = ov_pcm16;
                    sr        = bres.sample_rate;
                    total_ms += bres.total_ms;
                    audio_s   = static_cast<double>(ov_f32.size()) / static_cast<double>(sr);
                    rtf       = (total_ms / 1000.0) / std::max(1e-6, audio_s);
                    eff_engine += "+ap_bwe";
                }
            }
            char xhdr[384];
            std::snprintf(xhdr, sizeof(xhdr),
                          "X-Engine: %s\r\nX-Sample-Rate: %u\r\nX-Wav-Bit-Depth: %d\r\nX-Elapsed-Ms: %.2f\r\nX-Synthesis-Ms: %.2f\r\nX-Synth-Ms: %.2f\r\nX-Audio-Seconds: %.3f\r\nX-RTF: %.4f\r\n",
                          eff_engine.c_str(), sr, wav_bits, total_ms, total_ms, total_ms, audio_s, rtf);
            std::vector<uint8_t> encoded;
            if (wav_bits == 24) {
                encoded = llama_voice::io::encode_wav_pcm24(audio_f32, sr);
                send_http_response(fd, 200, "OK", "audio/wav", encoded.data(), encoded.size(), xhdr);
                return;
            }
            if (wav_bits == 32) {
                encoded = llama_voice::io::encode_wav_f32(audio_f32, sr);
                send_http_response(fd, 200, "OK", "audio/wav", encoded.data(), encoded.size(), xhdr);
                return;
            }
            const auto afmt = llama_voice::io::parse_audio_format(resp_fmt);
            const auto out_fmt = (afmt == llama_voice::io::AudioFormat::Unknown) ? llama_voice::io::AudioFormat::Wav : afmt;
            std::string enc_err;
            if (!llama_voice::io::encode_audio_pcm16(out_fmt, pcm16, sr, encoded, &enc_err)) {
                const std::string e = "{\"error\":{\"message\":\"" + json_escape(enc_err) + "\"}}";
                send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            } else {
                const std::string mime = (out_fmt == llama_voice::io::AudioFormat::Pcm)
                    ? ("audio/pcm; rate=" + std::to_string(sr) + "; channels=1")
                    : std::string(llama_voice::io::audio_format_mime(out_fmt));
                send_http_response(fd, 200, "OK", mime.c_str(), encoded.data(), encoded.size(), xhdr);
            }
        };

        auto send_chunked_pcm_header = [&](const char * engine_name) -> bool {
            std::ostringstream hdr;
            hdr << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: audio/pcm\r\n"
                << "Transfer-Encoding: chunked\r\n"
                << "X-Engine: " << engine_name << "\r\n"
                << "X-Sample-Rate: 24000\r\n"
                << "X-Channels: 1\r\n"
                << "X-Sample-Format: s16le\r\n"
                << "Connection: close\r\n\r\n";
            const std::string h = hdr.str();
            return send_all(fd, h.data(), h.size());
        };
        auto send_http_chunk = [&](const void * data, size_t nbytes) -> bool {
            if (nbytes == 0) return true;
            char sz[32];
            std::snprintf(sz, sizeof(sz), "%zx\r\n", nbytes);
            if (!send_all(fd, sz, std::strlen(sz))) return false;
            if (!send_all(fd, data, nbytes)) return false;
            return send_all(fd, "\r\n", 2);
        };
        auto end_http_chunks = [&]() {
            (void) send_all(fd, "0\r\n\r\n", 5);
        };

        std::string req_instruct_probe, req_lang_probe;
        if (!json_get_string(body, "instructions", req_instruct_probe) || req_instruct_probe.empty()) {
            (void) json_get_string(body, "instruct", req_instruct_probe);
        }
        (void) json_get_string(body, "language", req_lang_probe);

        if (state.use_breeze_tts_for(voice_name, model_name, input_text, req_instruct_probe, req_lang_probe)) {
            llama_voice::BreezeTtsSynthOptions bopts;
            bopts.speaker   = voice_name.empty() ? "S0" : voice_name;
            bopts.studio_fx = false;
            bopts.seed      = static_cast<uint32_t>(state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed));
            std::string sval;
            double dval = 0.0;
            bool bval = false;
            if (!req_instruct_probe.empty()) bopts.instruct = req_instruct_probe;
            if (json_get_number(body, "guidance_scale", dval)) bopts.guidance_scale = static_cast<float>(dval);
            if (json_get_number(body, "guidance_scale_ref", dval)) bopts.guidance_scale_ref = static_cast<float>(dval);
            if (json_get_number(body, "guidance_scale_ins", dval)) bopts.guidance_scale_ins = static_cast<float>(dval);
            if (json_get_number(body, "seed", dval)) bopts.seed = static_cast<uint32_t>(dval);
            if (json_get_bool(body, "studio_fx", bval)) bopts.studio_fx = bval;
            if (json_get_string(body, "ref_voice", sval) && !sval.empty() && !state.voices_dir.empty() &&
                sval.find('/') == std::string::npos && sval.find('\\') == std::string::npos &&
                sval.find("..") == std::string::npos) {
                const auto p1 = std::filesystem::path(state.voices_dir) / (sval + "-ref.wav");
                const auto p2 = std::filesystem::path(state.voices_dir) / (sval + ".wav");
                if (std::filesystem::exists(p1)) bopts.ref_wav_path = p1.string();
                else if (std::filesystem::exists(p2)) bopts.ref_wav_path = p2.string();
                if (json_get_string(body, "ref_text", sval) && !sval.empty()) bopts.ref_text = sval;
            }

            if (want_stream && resp_fmt == "pcm") {
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(input_text, {}, true);
                if (send_chunked_pcm_header("breeze-tts-2")) {
                    const std::vector<int16_t> gap(2400, 0);
                    double total_ms = 0.0, total_s = 0.0, first_ttfa_ms = 0.0;
                    bool write_ok = true;
                    for (size_t ci = 0; ci < clauses.size() && write_ok; ++ci) {
                        bool sent_gap = false;
                        auto bres = state.synthesize_breeze_tts_stream_locked(
                            clauses[ci], bopts,
                            [&](std::span<const float> chunk_f32, bool /*is_final*/) -> bool {
                                if (chunk_f32.empty()) return true;
                                std::vector<int16_t> pcm;
                                llama_voice::dsp::StudioFxChain::float_to_pcm16(chunk_f32, pcm);
                                total_s += static_cast<double>(pcm.size()) / 24000.0;
                                state.tap_playback_ref_pcm16(pcm, 24000);
                                if (ci > 0 && !sent_gap) {
                                    sent_gap = true;
                                    if (!send_http_chunk(gap.data(), gap.size() * sizeof(int16_t))) {
                                        write_ok = false;
                                        return false;
                                    }
                                }
                                if (!send_http_chunk(pcm.data(), pcm.size() * sizeof(int16_t))) {
                                    write_ok = false;
                                    return false;
                                }
                                return true;
                            },
                            (ci > 0) ? 5 : -1, 8);
                        if (ci == 0) first_ttfa_ms = bres.ttfa_ms;
                        total_ms += bres.total_ms;
                    }
                    end_http_chunks();
                    state.record_agent_turn(input_text);
                    std::fprintf(stderr, "[HTTP] /v1/audio/speech (breeze-tts-2 causal stream) ttfa=%.1f ms audio=%.2fs in %.1f ms\n",
                                 first_ttfa_ms, total_s, total_ms);
                }
                close_socket(fd);
                return;
            }
            auto bres = state.synthesize_breeze_tts_locked(input_text, bopts, /*keep_48k=*/true);
            state.tap_playback_ref_f32(bres.audio, bres.sample_rate);
            state.record_agent_turn(input_text);
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(bres.audio, pcm);
            const double audio_s = static_cast<double>(bres.audio.size()) / bres.sample_rate;
            const double rtf     = (bres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            send_encoded_speech("breeze-tts-2", bres.audio, pcm, bres.sample_rate, bres.total_ms, audio_s, rtf);
            std::fprintf(stderr, "[HTTP] /v1/audio/speech (breeze-tts-2) mode=%s cfg=%dB fmt=%s bits=%d audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         bres.mode.c_str(), bres.cfg_branches, resp_fmt.c_str(), wav_bits, audio_s, bres.total_ms, rtf);
            close_socket(fd);
            return;
        }

        if (state.use_qwen3_tts_for(voice_name, model_name, input_text, req_instruct_probe, req_lang_probe)) {
            llama_voice::Qwen3TtsSynthOptions qopts;
            qopts.speaker   = voice_name.empty() ? "ryan" : voice_name;
            qopts.language  = "auto";
            qopts.studio_fx = state.default_reverb_opts.studio_fx;
            std::string sval;
            double dval = 0.0;
            bool bval = false;
            if (!req_instruct_probe.empty()) qopts.instruct = req_instruct_probe;
            if (!req_lang_probe.empty()) qopts.language = req_lang_probe;
            if (json_get_number(body, "seed", dval)) qopts.seed = static_cast<uint32_t>(dval);
            if (json_get_bool(body, "studio_fx", bval)) qopts.studio_fx = bval;

            if (want_stream && resp_fmt == "pcm") {
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(input_text, {}, true);
                if (send_chunked_pcm_header("qwen3-tts-12hz")) {
                    const std::vector<int16_t> gap(2400, 0);
                    double total_ms = 0.0, total_s = 0.0, first_ttfa_ms = 0.0;
                    bool write_ok = true;
                    for (size_t ci = 0; ci < clauses.size() && write_ok; ++ci) {
                        bool sent_gap = false;
                        auto qres = state.synthesize_qwen3_tts_stream_locked(
                            clauses[ci], qopts,
                            [&](std::span<const float> chunk_f32, bool /*is_final*/) -> bool {
                                if (chunk_f32.empty()) return true;
                                std::vector<int16_t> pcm;
                                llama_voice::dsp::StudioFxChain::float_to_pcm16(chunk_f32, pcm);
                                total_s += static_cast<double>(pcm.size()) / 24000.0;
                                state.tap_playback_ref_pcm16(pcm, 24000);
                                if (ci > 0 && !sent_gap) {
                                    sent_gap = true;
                                    if (!send_http_chunk(gap.data(), gap.size() * sizeof(int16_t))) {
                                        write_ok = false;
                                        return false;
                                    }
                                }
                                if (!send_http_chunk(pcm.data(), pcm.size() * sizeof(int16_t))) {
                                    write_ok = false;
                                    return false;
                                }
                                return true;
                            },
                            (ci > 0) ? 6 : 12, 10);
                        if (ci == 0) first_ttfa_ms = qres.ttfa_ms;
                        total_ms += qres.total_ms;
                    }
                    end_http_chunks();
                    state.record_agent_turn(input_text);
                    std::fprintf(stderr, "[HTTP] /v1/audio/speech (qwen3-tts-12hz causal stream) voice=%s ttfa=%.1f ms audio=%.2fs in %.1f ms\n",
                                 qopts.speaker.c_str(), first_ttfa_ms, total_s, total_ms);
                }
                close_socket(fd);
                return;
            }
            auto qres = state.synthesize_qwen3_tts_locked(input_text, qopts);
            state.tap_playback_ref_f32(qres.audio, qres.sample_rate);
            state.record_agent_turn(input_text);
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(qres.audio, pcm);
            const double audio_s = static_cast<double>(qres.audio.size()) / qres.sample_rate;
            const double rtf     = (qres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            send_encoded_speech("qwen3-tts-12hz", qres.audio, pcm, qres.sample_rate, qres.total_ms, audio_s, rtf);
            std::fprintf(stderr, "[HTTP] /v1/audio/speech (qwen3-tts-12hz) voice=%s lang=%s fmt=%s bits=%d audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         qres.speaker.c_str(), qres.language.c_str(), resp_fmt.c_str(), wav_bits, audio_s, qres.total_ms, rtf);
            close_socket(fd);
            return;
        }

        if (state.use_kokoro_for(voice_name, model_name)) {
            llama_voice::KokoroSynthOptions kopts;
            kopts.voice     = voice_name.empty() ? "af_heart" : voice_name;
            kopts.studio_fx = state.default_reverb_opts.studio_fx;
            double dval = 0.0;
            bool bval = false;
            if (json_get_number(body, "speed", dval) && dval > 0.25 && dval < 4.0) kopts.speed = static_cast<float>(dval);
            if (json_get_number(body, "seed", dval)) kopts.rng_seed = static_cast<uint64_t>(dval);
            if (json_get_bool(body, "studio_fx", bval)) kopts.studio_fx = bval;
            if (json_get_bool(body, "is_phonemes", bval)) kopts.is_phonemes = bval;
            if (want_stream && resp_fmt == "pcm") {
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(input_text, {}, true);
                if (send_chunked_pcm_header("kokoro-82m")) {
                    const std::vector<int16_t> gap(2400, 0);
                    double total_ms = 0.0, total_s = 0.0;
                    (void) run_pipelined_clauses(
                        clauses,
                        [&](size_t ci, const std::string & clause) -> PipelinedClauseAudio {
                            PipelinedClauseAudio item;
                            item.index = ci;
                            auto kres = state.synthesize_kokoro_locked(clause, kopts);
                            llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
                            item.synth_ms = kres.total_ms;
                            item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
                            return item;
                        },
                        [&](const PipelinedClauseAudio & item) -> bool {
                            total_ms += item.synth_ms;
                            total_s  += item.audio_s;
                            state.tap_playback_ref_pcm16(item.pcm, 24000);
                            if (item.index > 0 && !send_http_chunk(gap.data(), gap.size() * sizeof(int16_t))) return false;
                            return send_http_chunk(item.pcm.data(), item.pcm.size() * sizeof(int16_t));
                        });
                    end_http_chunks();
                    state.record_agent_turn(input_text);
                    std::fprintf(stderr, "[HTTP] /v1/audio/speech (kokoro-82m stream) voice=%s audio=%.2fs in %.1f ms\n",
                                 kopts.voice.c_str(), total_s, total_ms);
                }
                close_socket(fd);
                return;
            }
            auto kres = state.synthesize_kokoro_locked(input_text, kopts);
            state.tap_playback_ref_f32(kres.audio, kres.sample_rate);
            state.record_agent_turn(input_text);
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, pcm);
            const double audio_s = static_cast<double>(kres.audio.size()) / kres.sample_rate;
            const double rtf     = (kres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            send_encoded_speech("kokoro-82m", kres.audio, pcm, kres.sample_rate, kres.total_ms, audio_s, rtf);
            std::fprintf(stderr, "[HTTP] /v1/audio/speech (kokoro-82m) voice=%s fmt=%s bits=%d audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         kopts.voice.c_str(), resp_fmt.c_str(), wav_bits, audio_s, kres.total_ms, rtf);
            close_socket(fd);
            return;
        }

        if (state.use_kale_for(voice_name, model_name)) {
            llama_voice::KaleSynthOptions kopts;
            kopts.voice     = voice_name.empty() ? "kenzie" : voice_name;
            kopts.speed     = 1.16f;
            kopts.studio_fx = state.default_reverb_opts.studio_fx;
            double dval = 0.0;
            bool bval = false;
            if (json_get_number(body, "speed", dval) && dval > 0.25 && dval < 4.0) {
                kopts.speed = static_cast<float>(dval);
            }
            if (json_get_number(body, "seed", dval)) {
                kopts.rng_seed = static_cast<uint64_t>(dval);
            }
            if (json_get_bool(body, "studio_fx", bval)) {
                kopts.studio_fx = bval;
            }
            if (want_stream && resp_fmt == "pcm") {
                const auto clauses = llama_voice::StreamChunker::split_for_synthesis(input_text, {}, true);
                if (send_chunked_pcm_header("kale-nano")) {
                    const std::vector<int16_t> gap(2400, 0);
                    double total_ms = 0.0;
                    double total_s  = 0.0;
                    (void) run_pipelined_clauses(
                        clauses,
                        [&](size_t ci, const std::string & clause) -> PipelinedClauseAudio {
                            PipelinedClauseAudio item;
                            item.index = ci;
                            auto kres = state.synthesize_kale_locked(clause, kopts);
                            llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
                            item.synth_ms = kres.total_ms;
                            item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
                            return item;
                        },
                        [&](const PipelinedClauseAudio & item) -> bool {
                            total_ms += item.synth_ms;
                            total_s  += item.audio_s;
                            state.tap_playback_ref_pcm16(item.pcm, 24000);
                            if (item.index > 0 && !send_http_chunk(gap.data(), gap.size() * sizeof(int16_t))) return false;
                            return send_http_chunk(item.pcm.data(), item.pcm.size() * sizeof(int16_t));
                        });
                    end_http_chunks();
                    std::fprintf(stderr, "[HTTP stream] /v1/audio/speech engine=kale-nano voice=%s clauses=%zu audio=%.2fs in %.1f ms\n",
                                 kopts.voice.c_str(), clauses.size(), total_s, total_ms);
                }
                close_socket(fd);
                return;
            }
            auto kres = state.synthesize_kale_locked(input_text, kopts);
            state.tap_playback_ref_f32(kres.audio, kres.sample_rate);
            std::vector<int16_t> pcm;
            llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, pcm);
            const double audio_s = static_cast<double>(kres.audio.size()) / kres.sample_rate;
            const double rtf     = (kres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            send_encoded_speech("kale-nano", kres.audio, pcm, kres.sample_rate, kres.total_ms, audio_s, rtf);
            std::fprintf(stderr, "[HTTP] /v1/audio/speech engine=kale-nano voice=%s bits=%d chars=%zu audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         kopts.voice.c_str(), wav_bits, input_text.size(), audio_s, kres.total_ms, rtf);
            close_socket(fd);
            return;
        }

        VoiceEntry entry;
        if (!state.try_resolve_voice(voice_name, entry)) {
            const std::string e = "{\"error\":{\"message\":\"no Reverb-TTS voices loaded yet; pass --voice or clone a voice via POST /v1/audio/voices/clone\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }
        llama_voice::SynthesisOptions opts = entry.defaults;
        double dval = 0.0;
        bool bval = false;
        if (json_get_number(body, "speed", dval) && dval > 0.25 && dval < 4.0) {
            opts.sampler.speed = static_cast<float>(dval);
        }
        if (json_get_number(body, "steps", dval) && dval >= 1 && dval <= 64) {
            opts.sampler.steps = static_cast<int>(dval);
        }
        if (json_get_number(body, "seed", dval)) {
            opts.sampler.seed = static_cast<int>(dval);
        }
        if (json_get_bool(body, "studio_fx", bval)) {
            opts.studio_fx = bval;
        }
        {
            std::string req_lang;
            if (json_get_string(body, "language", req_lang) && !req_lang.empty()) {
                opts.language = llama_voice::VoiceDirectives::normalize_tts_language(req_lang);
            }
        }

        if (want_stream && resp_fmt == "pcm") {
            const auto clauses = llama_voice::StreamChunker::split_for_synthesis(input_text, {}, true);
            if (send_chunked_pcm_header("reverb-tts")) {
                const std::vector<int16_t> gap(2400, 0);
                double total_ms = 0.0;
                double total_s  = 0.0;
                if (clauses.size() == 1) {
                    llama_voice::SynthesisResult st{};
                    (void) state.synthesize_streaming_locked(
                        clauses.front(),
                        voice_name,
                        &opts,
                        [&](std::span<const int16_t> pcm_chunk, uint32_t sr) -> bool {
                            total_s += static_cast<double>(pcm_chunk.size()) / static_cast<double>(sr);
                            state.tap_playback_ref_pcm16(pcm_chunk, sr);
                            return send_http_chunk(pcm_chunk.data(), pcm_chunk.size() * sizeof(int16_t));
                        },
                        &st);
                    total_ms = st.total_ms;
                } else {
                    (void) run_pipelined_clauses(
                        clauses,
                        [&](size_t ci, const std::string & clause) -> PipelinedClauseAudio {
                            PipelinedClauseAudio item;
                            item.index    = ci;
                            auto res      = state.synthesize_locked(clause, voice_name, &opts);
                            item.pcm      = std::move(res.audio_pcm16);
                            item.synth_ms = res.total_ms;
                            item.audio_s  = static_cast<double>(res.audio_f32.size()) / res.sample_rate;
                            return item;
                        },
                        [&](const PipelinedClauseAudio & item) -> bool {
                            total_ms += item.synth_ms;
                            total_s  += item.audio_s;
                            state.tap_playback_ref_pcm16(item.pcm, 24000);
                            if (item.index > 0 && !send_http_chunk(gap.data(), gap.size() * sizeof(int16_t))) return false;
                            return send_http_chunk(item.pcm.data(), item.pcm.size() * sizeof(int16_t));
                        });
                }
                end_http_chunks();
                state.record_agent_turn(input_text);
                std::fprintf(stderr, "[HTTP stream] /v1/audio/speech engine=reverb-tts voice=%s clauses=%zu audio=%.2fs in %.1f ms\n",
                             entry.name.c_str(), clauses.size(), total_s, total_ms);
            }
            close_socket(fd);
            return;
        }

        auto res = state.synthesize_locked(input_text, voice_name, &opts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, 0, /*keep_48k=*/true);
        state.tap_playback_ref_f32(res.audio_f32, res.sample_rate);
        state.record_agent_turn(input_text);
        const double audio_s = static_cast<double>(res.audio_f32.size()) / res.sample_rate;
        const double rtf     = (res.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
        send_encoded_speech("reverb-tts", res.audio_f32, res.audio_pcm16, res.sample_rate, res.total_ms, audio_s, rtf);

        std::fprintf(stderr, "[HTTP] /v1/audio/speech engine=reverb-tts voice=%s bits=%d chars=%zu audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                     entry.name.c_str(), wav_bits, input_text.size(), audio_s, res.total_ms, rtf);
        close_socket(fd);
        return;
    }

    // Native lightweight MCP JSON-RPC 2.0 endpoint (POST /mcp)
    if (method == "POST" && path == "/mcp") {
        std::string rpc_method;
        const std::string id_raw = json_get_id_raw(body);
        if (!json_get_top_string(body, "method", rpc_method)) {
            const std::string e = "{\"jsonrpc\":\"2.0\",\"id\":" + id_raw +
                                  ",\"error\":{\"code\":-32600,\"message\":\"invalid JSON-RPC 2.0 request: missing method\"}}";
            send_http_response(fd, 400, "Bad Request", "application/json", e.data(), e.size());
            close_socket(fd);
            return;
        }

        auto send_mcp_result = [&](const std::string & result_json) {
            const std::string resp = "{\"jsonrpc\":\"2.0\",\"id\":" + id_raw + ",\"result\":" + result_json + "}";
            send_http_response(fd, 200, "OK", "application/json", resp.data(), resp.size());
        };
        auto send_mcp_error = [&](int code, const std::string & msg) {
            const std::string resp = "{\"jsonrpc\":\"2.0\",\"id\":" + id_raw +
                                     ",\"error\":{\"code\":" + std::to_string(code) +
                                     ",\"message\":\"" + json_escape(msg) + "\"}}";
            send_http_response(fd, 200, "OK", "application/json", resp.data(), resp.size());
        };
        auto send_mcp_tool_json = [&](const std::string & payload_json, bool is_error = false) {
            const std::string res = "{\"content\":[{\"type\":\"text\",\"text\":\"" +
                                    json_escape(payload_json) + "\"}],\"isError\":" +
                                    (is_error ? "true" : "false") + "}";
            send_mcp_result(res);
        };

        if (rpc_method.rfind("notifications/", 0) == 0) {
            send_http_response(fd, 202, "Accepted", "application/json", "", 0);
            close_socket(fd);
            return;
        }
        if (rpc_method == "initialize") {
            send_mcp_result(
                "{\"protocolVersion\":\"2024-11-05\","
                "\"capabilities\":{\"tools\":{\"listChanged\":false}},"
                "\"serverInfo\":{\"name\":\"llama-voice.cpp\",\"version\":\"0.6.1\"}}");
            close_socket(fd);
            return;
        }
        if (rpc_method == "ping") {
            send_mcp_result("{}");
            close_socket(fd);
            return;
        }
        if (rpc_method == "tools/list") {
            static const std::string kMcpTools =
                "{\"tools\":["
                "{\"name\":\"server_status\",\"description\":\"Return live llama-voice.cpp server capabilities, backend, default voice, RSS memory, and loaded engines.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"
                "{\"name\":\"list_voices\",\"description\":\"List available TTS voices across Reverb/OmniVoice, Kale, Kokoro, Qwen3-TTS, and Breeze-TTS-2.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"
                "{\"name\":\"synthesize_speech\",\"description\":\"Synthesize speech from text using the configured TTS engine and return WAV audio (16-bit, 24-bit, or 32-bit float) to output_path or as base64.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\",\"description\":\"Text to speak\"},\"voice\":{\"type\":\"string\",\"description\":\"Voice name\"},\"model\":{\"type\":\"string\",\"description\":\"Optional engine override\"},\"instructions\":{\"type\":\"string\",\"description\":\"Optional acting/voice direction prompt\"},\"language\":{\"type\":\"string\",\"description\":\"Optional language code (e.g. en, fr, bs, ar)\"},\"steps\":{\"type\":\"integer\",\"description\":\"Diffusion refinement steps (Reverb/OmniVoice)\"},\"seed\":{\"type\":\"integer\",\"description\":\"RNG seed\"},\"wav_format\":{\"type\":\"string\",\"description\":\"pcm16, pcm24, or f32\"},\"output_path\":{\"type\":\"string\",\"description\":\"Optional local output WAV path\"}},\"required\":[\"text\"]}},"
                "{\"name\":\"transcribe_audio\",\"description\":\"Transcribe WAV/MP3/FLAC/Opus audio from audio_path or audio_base64 via the configured STT engine.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"audio_path\":{\"type\":\"string\",\"description\":\"Path to local audio file\"},\"audio_base64\":{\"type\":\"string\",\"description\":\"Base64-encoded audio file bytes\"},\"language\":{\"type\":\"string\",\"description\":\"Optional language hint\"}}}},"
                "{\"name\":\"restore_audio\",\"description\":\"Denoise and/or 48 kHz studio-restore audio from audio_path or audio_base64 via DPDFNet8 and LavaSR v2.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"audio_path\":{\"type\":\"string\",\"description\":\"Path to local audio file\"},\"audio_base64\":{\"type\":\"string\",\"description\":\"Base64-encoded audio file bytes\"},\"mode\":{\"type\":\"string\",\"description\":\"restore, denoise, or upscale\"},\"wav_format\":{\"type\":\"string\",\"description\":\"pcm16, pcm24, or f32\"},\"output_path\":{\"type\":\"string\",\"description\":\"Optional local output WAV path\"}}}}"
                "]}";
            send_mcp_result(kMcpTools);
            close_socket(fd);
            return;
        }
        if (rpc_method == "tools/call") {
            std::string params_json;
            (void) json_get_object(body, "params", params_json);
            std::string tool_name;
            if (!json_get_top_string(params_json, "name", tool_name) || tool_name.empty()) {
                send_mcp_error(-32602, "missing params.name");
                close_socket(fd);
                return;
            }
            std::string args_json = "{}";
            (void) json_get_object(params_json, "arguments", args_json);

            if (tool_name == "server_status") {
                const std::string bname = !state.gpu_backend_name.empty()
                    ? state.gpu_backend_name
                    : ((state.has_kale() || state.has_wake() || state.dpdfnet.is_loaded()) ? "CPU" : "none");
                size_t vcount = 0;
                std::string def_v;
                {
                    std::lock_guard<std::mutex> mlk(state.meta_mu);
                    def_v = state.default_voice_meta;
                    for (const auto & [k, v] : state.voices_meta) {
                        if (!llama_voice::VoiceDirectives::is_mood_subprofile_name(k)) ++vcount;
                    }
                }
                if (state.has_kale() && state.kale.is_loaded()) vcount += state.kale.voices().size();
                if (state.has_kokoro()) vcount += state.kokoro_voices_cache.size();
                if (state.has_qwen3_tts()) vcount += state.qwen3_tts_speakers_cache.size();
                if (state.has_breeze_tts()) ++vcount;
                std::ostringstream js;
                js << "{\"status\":\"ok\",\"backend\":\"" << json_escape(bname)
                   << "\",\"default_voice\":\"" << json_escape(def_v)
                   << "\",\"voice_count\":" << vcount
                   << ",\"rss_mb\":" << cur_rss_mb()
                   << ",\"pronunciation_rules\":" << llama_voice::PronunciationLexicon::global().size()
                   << ",\"tts_enabled\":" << (state.has_tts() ? "true" : "false")
                   << ",\"stt_enabled\":" << (state.has_stt() ? "true" : "false")
                   << ",\"denoise_enabled\":" << (state.has_isolator() ? "true" : "false")
                   << ",\"restorer_enabled\":" << (state.has_restorer() ? "true" : "false")
                   << ",\"breeze_tts_enabled\":" << (state.has_breeze_tts() ? "true" : "false")
                   << ",\"omnivoice_enabled\":" << (state.has_omnivoice() ? "true" : "false")
                   << ",\"qwen3_tts_enabled\":" << (state.has_qwen3_tts() ? "true" : "false")
                   << ",\"kokoro_enabled\":" << (state.has_kokoro() ? "true" : "false")
                   << ",\"kale_enabled\":" << (state.has_kale() ? "true" : "false") << "}";
                send_mcp_tool_json(js.str(), false);
                close_socket(fd);
                return;
            }

            if (tool_name == "list_voices") {
                std::ostringstream js;
                bool first = true;
                js << "{\"default_voice\":\"" << json_escape(state.get_default_voice()) << "\",\"voices\":[";
                {
                    std::lock_guard<std::mutex> mlk(state.meta_mu);
                    for (const auto & [k, v] : state.voices_meta) {
                        if (llama_voice::VoiceDirectives::is_mood_subprofile_name(k)) continue;
                        if (!first) js << ",";
                        first = false;
                        js << "{\"name\":\"" << json_escape(k) << "\",\"engine\":\"reverb-tts\",\"language\":\"" << json_escape(v.language) << "\"}";
                    }
                }
                if (state.has_kale() && state.kale.is_loaded()) {
                    for (const auto & kv : state.kale.voices()) {
                        if (!first) js << ",";
                        first = false;
                        js << "{\"name\":\"" << json_escape(kv.name) << "\",\"engine\":\"kale-nano\",\"language\":\"" << json_escape(kv.accent) << "\"}";
                    }
                }
                if (state.has_kokoro() && !state.kokoro_voices_cache.empty()) {
                    for (const auto & kv : state.kokoro_voices_cache) {
                        if (!first) js << ",";
                        first = false;
                        js << "{\"name\":\"" << json_escape(kv.id) << "\",\"engine\":\"kokoro-82m\",\"language\":\"" << json_escape(kv.language) << "\"}";
                    }
                }
                if (state.has_qwen3_tts() && !state.qwen3_tts_speakers_cache.empty()) {
                    for (const auto & spk : state.qwen3_tts_speakers_cache) {
                        if (!first) js << ",";
                        first = false;
                        js << "{\"name\":\"qwen:" << json_escape(spk) << "\",\"engine\":\"qwen3-tts-12hz\",\"language\":\"multilingual\"}";
                    }
                }
                if (state.has_breeze_tts()) {
                    if (!first) js << ",";
                    first = false;
                    js << "{\"name\":\"breeze:S0\",\"engine\":\"breeze-tts-2\",\"language\":\"en\"}";
                }
                js << "]}";
                send_mcp_tool_json(js.str(), false);
                close_socket(fd);
                return;
            }

            if (tool_name == "synthesize_speech") {
                if (!state.has_tts()) {
                    send_mcp_tool_json("{\"error\":\"TTS model not configured\"}", true);
                    close_socket(fd);
                    return;
                }
                std::string text_arg, voice_arg, model_arg, instr_arg, lang_arg, wav_fmt_arg, out_path_arg;
                if (!json_get_string(args_json, "text", text_arg) || text_arg.empty()) {
                    send_mcp_tool_json("{\"error\":\"missing required argument: text\"}", true);
                    close_socket(fd);
                    return;
                }
                (void) json_get_string(args_json, "voice", voice_arg);
                (void) json_get_string(args_json, "model", model_arg);
                (void) json_get_string(args_json, "instructions", instr_arg);
                (void) json_get_string(args_json, "language", lang_arg);
                (void) json_get_string(args_json, "wav_format", wav_fmt_arg);
                (void) json_get_string(args_json, "output_path", out_path_arg);
                const int bits = llama_voice::io::parse_wav_bit_depth(wav_fmt_arg);
                double steps_d = 0.0, seed_d = 0.0;
                const bool has_steps = json_get_number(args_json, "steps", steps_d);
                const bool has_seed  = json_get_number(args_json, "seed", seed_d);

                std::vector<float> audio_f32;
                uint32_t out_sr = 24000;
                double synth_ms = 0.0;
                std::string eng = "reverb-tts";

                if (state.use_breeze_tts_for(voice_arg, model_arg, text_arg, instr_arg, lang_arg)) {
                    llama_voice::BreezeTtsSynthOptions bopts;
                    bopts.speaker   = voice_arg.empty() ? "S0" : voice_arg;
                    bopts.instruct  = instr_arg;
                    bopts.studio_fx = false;
                    bopts.seed      = has_seed ? static_cast<uint32_t>(seed_d)
                                               : static_cast<uint32_t>(state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed));
                    auto bres = state.synthesize_breeze_tts_locked(text_arg, bopts, /*keep_48k=*/true);
                    audio_f32 = std::move(bres.audio);
                    out_sr    = bres.sample_rate;
                    synth_ms  = bres.total_ms;
                    eng       = "breeze-tts-2";
                } else if (state.use_qwen3_tts_for(voice_arg, model_arg, text_arg, instr_arg, lang_arg)) {
                    llama_voice::Qwen3TtsSynthOptions qopts;
                    qopts.speaker   = voice_arg.empty() ? "ryan" : voice_arg;
                    qopts.language  = lang_arg.empty() ? "auto" : lang_arg;
                    qopts.instruct  = instr_arg;
                    qopts.studio_fx = state.default_reverb_opts.studio_fx;
                    if (has_seed) qopts.seed = static_cast<uint32_t>(seed_d);
                    auto qres = state.synthesize_qwen3_tts_locked(text_arg, qopts);
                    audio_f32 = std::move(qres.audio);
                    out_sr    = qres.sample_rate;
                    synth_ms  = qres.total_ms;
                    eng       = "qwen3-tts-12hz";
                } else if (state.use_kokoro_for(voice_arg, model_arg)) {
                    llama_voice::KokoroSynthOptions kopts;
                    kopts.voice     = voice_arg.empty() ? "af_heart" : voice_arg;
                    kopts.studio_fx = state.default_reverb_opts.studio_fx;
                    if (has_seed) kopts.rng_seed = static_cast<uint64_t>(seed_d);
                    auto kres = state.synthesize_kokoro_locked(text_arg, kopts);
                    audio_f32 = std::move(kres.audio);
                    out_sr    = kres.sample_rate;
                    synth_ms  = kres.total_ms;
                    eng       = "kokoro-82m";
                } else if (state.use_kale_for(voice_arg, model_arg)) {
                    llama_voice::KaleSynthOptions kopts;
                    kopts.voice     = voice_arg.empty() ? "kenzie" : voice_arg;
                    kopts.speed     = 1.16f;
                    kopts.studio_fx = state.default_reverb_opts.studio_fx;
                    if (has_seed) kopts.rng_seed = static_cast<uint64_t>(seed_d);
                    auto kres = state.synthesize_kale_locked(text_arg, kopts);
                    audio_f32 = std::move(kres.audio);
                    out_sr    = kres.sample_rate;
                    synth_ms  = kres.total_ms;
                    eng       = "kale-nano";
                } else {
                    VoiceEntry entry;
                    if (!state.try_resolve_voice(voice_arg, entry)) {
                        send_mcp_tool_json("{\"error\":\"no Reverb/OmniVoice voices loaded\"}", true);
                        close_socket(fd);
                        return;
                    }
                    llama_voice::SynthesisOptions opts = entry.defaults;
                    if (has_steps && steps_d >= 1 && steps_d <= 64) opts.sampler.steps = static_cast<int>(steps_d);
                    if (has_seed) opts.sampler.seed = static_cast<int>(seed_d);
                    if (!lang_arg.empty()) opts.language = llama_voice::VoiceDirectives::normalize_tts_language(lang_arg);
                    auto res = state.synthesize_locked(text_arg, voice_arg, &opts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, 0, /*keep_48k=*/true);
                    audio_f32 = std::move(res.audio_f32);
                    out_sr    = res.sample_rate;
                    synth_ms  = res.total_ms;
                    eng       = "reverb-tts";
                }

                std::vector<uint8_t> wav_bytes;
                if (bits == 24) {
                    wav_bytes = llama_voice::io::encode_wav_pcm24(audio_f32, out_sr);
                } else if (bits == 32) {
                    wav_bytes = llama_voice::io::encode_wav_f32(audio_f32, out_sr);
                } else {
                    std::vector<int16_t> pcm16;
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(audio_f32, pcm16);
                    wav_bytes = llama_voice::io::encode_wav_pcm16(pcm16, out_sr);
                }
                const double audio_s = static_cast<double>(audio_f32.size()) / std::max<uint32_t>(1, out_sr);
                const double rtf = (synth_ms / 1000.0) / std::max(1e-6, audio_s);

                std::ostringstream js;
                js << "{\"ok\":true,\"engine\":\"" << json_escape(eng)
                   << "\",\"sample_rate\":" << out_sr
                   << ",\"wav_bits\":" << bits
                   << ",\"audio_s\":" << audio_s
                   << ",\"synth_ms\":" << synth_ms
                   << ",\"rtf\":" << rtf
                   << ",\"bytes\":" << wav_bytes.size();
                if (!out_path_arg.empty()) {
                    std::FILE * wf = std::fopen(out_path_arg.c_str(), "wb");
                    if (!wf || std::fwrite(wav_bytes.data(), 1, wav_bytes.size(), wf) != wav_bytes.size()) {
                        if (wf) std::fclose(wf);
                        send_mcp_tool_json("{\"error\":\"failed to write output_path\"}", true);
                        close_socket(fd);
                        return;
                    }
                    std::fclose(wf);
                    js << ",\"output_path\":\"" << json_escape(out_path_arg) << "\"}";
                } else {
                    const std::string b64 = llama_voice::ws::base64_encode(wav_bytes.data(), wav_bytes.size());
                    js << ",\"audio_base64\":\"" << b64 << "\"}";
                }
                send_mcp_tool_json(js.str(), false);
                std::fprintf(stderr, "[MCP] synthesize_speech engine=%s bits=%d audio=%.2fs in %.1f ms\n",
                             eng.c_str(), bits, audio_s, synth_ms);
                close_socket(fd);
                return;
            }

            if (tool_name == "transcribe_audio") {
                if (!state.has_stt()) {
                    send_mcp_tool_json("{\"error\":\"STT model not configured\"}", true);
                    close_socket(fd);
                    return;
                }
                std::string audio_path_arg, audio_b64_arg, lang_arg;
                (void) json_get_string(args_json, "audio_path", audio_path_arg);
                (void) json_get_string(args_json, "audio_base64", audio_b64_arg);
                (void) json_get_string(args_json, "language", lang_arg);
                std::vector<float> samples;
                uint32_t sr = 16000;
                std::string derr;
                bool decoded_ok = false;
                if (!audio_path_arg.empty()) {
                    decoded_ok = llama_voice::io::read_audio_file(audio_path_arg, samples, sr, &derr);
                } else if (!audio_b64_arg.empty()) {
                    const auto raw = llama_voice::ws::base64_decode(audio_b64_arg);
                    decoded_ok = llama_voice::io::decode_audio_bytes(raw, samples, sr, &derr);
                } else {
                    send_mcp_tool_json("{\"error\":\"provide audio_path or audio_base64\"}", true);
                    close_socket(fd);
                    return;
                }
                if (!decoded_ok || samples.empty()) {
                    send_mcp_tool_json("{\"error\":\"failed to decode audio: " + json_escape(derr) + "\"}", true);
                    close_socket(fd);
                    return;
                }
                auto stt_res = state.transcribe_locked(samples, sr, 0, true, lang_arg);
                const double audio_s = static_cast<double>(samples.size()) / std::max<uint32_t>(1, sr);
                std::ostringstream js;
                js << "{\"ok\":true,\"text\":\"" << json_escape(stt_res.text)
                   << "\",\"avg_logprob\":" << stt_res.avg_logprob
                   << ",\"audio_s\":" << audio_s
                   << ",\"total_ms\":" << stt_res.total_ms
                   << ",\"language\":\"" << json_escape(lang_arg) << "\"}";
                send_mcp_tool_json(js.str(), false);
                std::fprintf(stderr, "[MCP] transcribe_audio audio=%.2fs in %.1f ms -> %s\n",
                             audio_s, stt_res.total_ms, stt_res.text.c_str());
                close_socket(fd);
                return;
            }

            if (tool_name == "restore_audio") {
                if (!state.has_isolator() && !state.has_restorer()) {
                    send_mcp_tool_json("{\"error\":\"no denoiser or speech restorer configured\"}", true);
                    close_socket(fd);
                    return;
                }
                std::string audio_path_arg, audio_b64_arg, mode_arg = "restore", wav_fmt_arg, out_path_arg;
                (void) json_get_string(args_json, "audio_path", audio_path_arg);
                (void) json_get_string(args_json, "audio_base64", audio_b64_arg);
                (void) json_get_string(args_json, "mode", mode_arg);
                (void) json_get_string(args_json, "wav_format", wav_fmt_arg);
                (void) json_get_string(args_json, "output_path", out_path_arg);
                const int bits = llama_voice::io::parse_wav_bit_depth(wav_fmt_arg);

                std::vector<float> samples;
                uint32_t sr = 16000;
                std::string derr;
                bool decoded_ok = false;
                if (!audio_path_arg.empty()) {
                    decoded_ok = llama_voice::io::read_audio_file(audio_path_arg, samples, sr, &derr);
                } else if (!audio_b64_arg.empty()) {
                    const auto raw = llama_voice::ws::base64_decode(audio_b64_arg);
                    decoded_ok = llama_voice::io::decode_audio_bytes(raw, samples, sr, &derr);
                } else {
                    send_mcp_tool_json("{\"error\":\"provide audio_path or audio_base64\"}", true);
                    close_socket(fd);
                    return;
                }
                if (!decoded_ok || samples.empty()) {
                    send_mcp_tool_json("{\"error\":\"failed to decode audio: " + json_escape(derr) + "\"}", true);
                    close_socket(fd);
                    return;
                }
                std::vector<float> stage_f = std::move(samples);
                uint32_t out_sr = sr;
                double infer_ms = 0.0;
                const bool want_denoise = (mode_arg != "upscale") && state.has_isolator();
                const bool want_restore = (mode_arg == "restore" || mode_arg == "upscale") && state.has_restorer();
                if (want_denoise && state.isolator_is_dpdfnet) {
                    llama_voice::DpdfNetStats dst{};
                    stage_f = state.dpdfnet.denoise(stage_f, static_cast<int>(out_sr),
                                                    state.audio_filter_attn_limit_db,
                                                    state.audio_filter_natural, &dst);
                    infer_ms += dst.total_ms;
                }
                if (want_restore) {
                    llama_voice::SpeechRestoreOptions ropts;
                    ropts.lr_cutoff_hz = state.restorer_cutoff_hz;
                    llama_voice::SpeechRestoreResult rres;
                    {
                        std::lock_guard<std::mutex> lk(state.synth_mu);
                        rres = state.restorer.restore(stage_f, out_sr, ropts);
                        state.last_activity_ms.store(ServerState::now_ms());
                    }
                    stage_f = std::move(rres.audio_48k);
                    out_sr  = rres.sample_rate;
                    infer_ms += rres.total_ms;
                }
                std::vector<uint8_t> wav_bytes;
                if (bits == 24) {
                    wav_bytes = llama_voice::io::encode_wav_pcm24(stage_f, out_sr);
                } else if (bits == 32) {
                    wav_bytes = llama_voice::io::encode_wav_f32(stage_f, out_sr);
                } else {
                    std::vector<int16_t> pcm16;
                    llama_voice::dsp::StudioFxChain::float_to_pcm16(stage_f, pcm16);
                    wav_bytes = llama_voice::io::encode_wav_pcm16(pcm16, out_sr);
                }
                const double audio_s = static_cast<double>(stage_f.size()) / std::max<uint32_t>(1, out_sr);
                std::ostringstream js;
                js << "{\"ok\":true,\"mode\":\"" << json_escape(mode_arg)
                   << "\",\"sample_rate\":" << out_sr
                   << ",\"wav_bits\":" << bits
                   << ",\"audio_s\":" << audio_s
                   << ",\"infer_ms\":" << infer_ms
                   << ",\"bytes\":" << wav_bytes.size();
                if (!out_path_arg.empty()) {
                    std::FILE * wf = std::fopen(out_path_arg.c_str(), "wb");
                    if (!wf || std::fwrite(wav_bytes.data(), 1, wav_bytes.size(), wf) != wav_bytes.size()) {
                        if (wf) std::fclose(wf);
                        send_mcp_tool_json("{\"error\":\"failed to write output_path\"}", true);
                        close_socket(fd);
                        return;
                    }
                    std::fclose(wf);
                    js << ",\"output_path\":\"" << json_escape(out_path_arg) << "\"}";
                } else {
                    const std::string b64 = llama_voice::ws::base64_encode(wav_bytes.data(), wav_bytes.size());
                    js << ",\"audio_base64\":\"" << b64 << "\"}";
                }
                send_mcp_tool_json(js.str(), false);
                std::fprintf(stderr, "[MCP] restore_audio mode=%s sr=%u->%u bits=%d audio=%.2fs in %.1f ms\n",
                             mode_arg.c_str(), sr, out_sr, bits, audio_s, infer_ms);
                close_socket(fd);
                return;
            }

            send_mcp_error(-32601, "unknown MCP tool: " + tool_name);
            close_socket(fd);
            return;
        }

        send_mcp_error(-32601, "unknown MCP method: " + rpc_method);
        close_socket(fd);
        return;
    }

    const std::string nf = "{\"error\":{\"message\":\"not found\"}}";
    send_http_response(fd, 404, "Not Found", "application/json", nf.data(), nf.size());
    close_socket(fd);
}

// ============================================================================
// Protocol B: Home Assistant Wyoming TCP Protocol (JSONL + binary payload)
// ============================================================================

struct WyomingEvent {
    std::string          type;
    std::string          data_json;
    std::vector<uint8_t> payload;
};

bool wyoming_read_event(SocketHandle fd, WyomingEvent & ev) {
    std::string hdr_line;
    if (!recv_line(fd, hdr_line)) return false;
    if (hdr_line.empty()) return false;

    ev.type.clear();
    ev.data_json.clear();
    ev.payload.clear();

    if (!json_get_string(hdr_line, "type", ev.type)) return false;

    double data_len_d = 0.0, payload_len_d = 0.0;
    const size_t data_len    = json_get_number(hdr_line, "data_length", data_len_d) ? static_cast<size_t>(data_len_d) : 0;
    const size_t payload_len = json_get_number(hdr_line, "payload_length", payload_len_d) ? static_cast<size_t>(payload_len_d) : 0;

    if (data_len > 0) {
        ev.data_json.resize(data_len);
        if (!recv_exact(fd, ev.data_json.data(), data_len)) return false;
    } else {
        // Inline "data": {...} inside header line
        const size_t dp = hdr_line.find("\"data\"");
        if (dp != std::string::npos) {
            ev.data_json = hdr_line.substr(dp);
        }
    }
    if (payload_len > 0) {
        ev.payload.resize(payload_len);
        if (!recv_exact(fd, ev.payload.data(), payload_len)) return false;
    }
    return true;
}

bool wyoming_write_event(
    SocketHandle fd,
    const std::string & type,
    const std::string & data_json = "",
    const void * payload = nullptr,
    size_t payload_len = 0) {
    std::ostringstream hdr;
    hdr << "{\"type\":\"" << json_escape(type) << "\"";
    if (!data_json.empty()) hdr << ",\"data_length\":" << data_json.size();
    if (payload_len > 0)    hdr << ",\"payload_length\":" << payload_len;
    hdr << "}\n";
    const std::string h = hdr.str();
    if (!send_all(fd, h.data(), h.size())) return false;
    if (!data_json.empty() && !send_all(fd, data_json.data(), data_json.size())) return false;
    if (payload_len > 0 && !send_all(fd, payload, payload_len)) return false;
    return true;
}

bool has_speech_chars(const std::string & s) {
    for (unsigned char c : s) {
        if (std::isalnum(c)) return true;
    }
    return false;
}

enum WyomingRoleMask : uint32_t {
    kWyoReverb = 1u << 0,
    kWyoKale   = 1u << 1,
    kWyoStt    = 1u << 2,
    kWyoWake   = 1u << 3,
    kWyoAll    = kWyoReverb | kWyoKale | kWyoStt | kWyoWake,
};

struct WyomingBindSpec {
    std::string role_name;
    std::string host = "127.0.0.1";
    int         port = 0;
    uint32_t    mask = kWyoAll;
};

bool parse_wyoming_bind(const std::string & spec, WyomingBindSpec & out) {
    // Format: role=host:port or role=port (role in {all, tts, reverb, kale, stt, asr, wake})
    const size_t eq = spec.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) return false;
    std::string role = spec.substr(0, eq);
    for (char & c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string addr = spec.substr(eq + 1);
    const size_t colon = addr.rfind(':');
    if (colon != std::string::npos) {
        out.host = addr.substr(0, colon);
        out.port = std::atoi(addr.substr(colon + 1).c_str());
    } else {
        out.host = "127.0.0.1";
        out.port = std::atoi(addr.c_str());
    }
    if (out.host.empty() || out.port <= 0) return false;
    out.role_name = role;
    if (role == "all")         out.mask = kWyoAll;
    else if (role == "tts")    out.mask = kWyoReverb | kWyoKale;
    else if (role == "reverb") out.mask = kWyoReverb;
    else if (role == "kale")   out.mask = kWyoKale;
    else if (role == "stt" || role == "asr") out.mask = kWyoStt;
    else if (role == "wake")   out.mask = kWyoWake;
    else return false;
    return true;
}

std::string build_wyoming_info_json(const ServerState & state, uint32_t role_mask = kWyoAll) {
    std::ostringstream js;
    js << "{";
    bool need_comma = false;
    const bool show_reverb = ((role_mask & kWyoReverb) != 0) && state.has_reverb();
    const bool show_kale   = ((role_mask & kWyoKale)   != 0) && state.has_kale();
    const bool show_kokoro = ((role_mask & (kWyoReverb | kWyoKale)) != 0) && state.has_kokoro();
    const bool show_qwen3  = ((role_mask & (kWyoReverb | kWyoKale)) != 0) && state.has_qwen3_tts();
    const bool show_breeze = ((role_mask & (kWyoReverb | kWyoKale)) != 0) && state.has_breeze_tts();
    if (show_reverb || show_kale || show_kokoro || show_qwen3 || show_breeze) {
        js << "\"tts\":[{\"name\":\"llama-voice.cpp\",\"description\":\"Native C++20/ggml-vulkan & CPU Unified TTS (Reverb-TTS + OmniVoice + Breeze-TTS-2 + Qwen3-TTS-12Hz + Kokoro-82M + Kale-Nano)\","
           << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
           << "\"installed\":true,\"version\":\"0.6.1\",\"supports_synthesize_streaming\":true,\"voices\":[";
        bool first = true;
        if (show_reverb) {
            std::lock_guard<std::mutex> mlk(state.meta_mu);
            for (const auto & [k, v] : state.voices_meta) {
                if (llama_voice::VoiceDirectives::is_mood_subprofile_name(k)) continue;
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(k) << "\",\"description\":\"" << json_escape(v.description)
                   << "\",\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
                   << "\"installed\":true,\"version\":\"1.0\",\"languages\":[\"" << json_escape(v.language)
                   << "\",\"en-us\",\"en-gb\",\"fr\",\"fr-fr\",\"es\",\"it\",\"de\",\"pl\",\"pt\"";
                if (state.has_omnivoice()) {
                    js << ",\"bs\",\"hr\",\"sr\",\"ar\",\"arb\",\"ro\",\"ru\",\"uk\",\"tr\",\"el\",\"nl\",\"he\",\"fa\",\"hi\",\"ja\",\"ko\",\"zh\",\"vi\",\"th\"";
                }
                js << "]}";
            }
        }
        if (show_kale && state.kale.is_loaded()) {
            for (const auto & kv : state.kale.voices()) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(kv.name) << "\",\"description\":\"" << json_escape(kv.description)
                   << "\",\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
                   << "\"installed\":true,\"version\":\"1.0\",\"languages\":[\"en\",\"" << json_escape(kv.accent) << "\"]}";
            }
        }
        if (state.has_kokoro() && !state.kokoro_voices_cache.empty()) {
            for (const auto & kv : state.kokoro_voices_cache) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"" << json_escape(kv.id) << "\",\"description\":\"Kokoro-82M (" << json_escape(kv.language) << ")\""
                   << ",\"attribution\":{\"name\":\"hexgrad/Kokoro-82M\",\"url\":\"https://huggingface.co/hexgrad/Kokoro-82M\"},"
                   << "\"installed\":true,\"version\":\"1.0\",\"languages\":[\"" << json_escape(kv.language) << "\"";
                const auto dash = kv.language.find('-');
                if (dash != std::string::npos && dash > 0) {
                    js << ",\"" << json_escape(kv.language.substr(0, dash)) << "\"";
                }
                js << "]}";
            }
        }
        if (show_qwen3 && !state.qwen3_tts_speakers_cache.empty()) {
            for (const auto & spk : state.qwen3_tts_speakers_cache) {
                if (!first) js << ",";
                first = false;
                js << "{\"name\":\"qwen:" << json_escape(spk) << "\",\"description\":\"Qwen3-TTS-12Hz (" << json_escape(spk) << ")\","
                   << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
                   << "\"installed\":true,\"version\":\"1.0\",\"languages\":[\"en\",\"fr\",\"de\",\"es\",\"it\",\"pt\",\"ru\",\"zh\",\"ja\",\"ko\"]}";
            }
        }
        if (show_breeze) {
            if (!first) js << ",";
            first = false;
            js << "{\"name\":\"breeze:S0\",\"description\":\"Breeze-TTS-2 Expressive Actor (Voice Design, Clone, Dual-CFG, (laugh)/(sigh))\","
               << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
               << "\"installed\":true,\"version\":\"1.0\",\"languages\":[\"en\",\"en-us\",\"en-gb\",\"fr\",\"fr-fr\",\"zh\",\"ja\",\"ko\"]}";
        }
        js << "]}]";
        need_comma = true;
    }
    if (((role_mask & kWyoStt) != 0) && state.has_stt()) {
        if (need_comma) js << ",";
        const bool ext_vad = !state.wyoming_server_vad_active();
        const char * stt_desc = state.stt_is_cohere
            ? (state.has_lazy_whisper()
                ? "Native C++20/ggml-vulkan Cohere Transcribe 2.0 + Lazy Whisper Multilingual STT"
                : "Native C++20/ggml-vulkan Cohere Transcribe 2.0 Multilingual STT")
            : (state.stt_is_whisper
                ? "Native C++20/ggml-vulkan Whisper Multilingual STT"
                : "Native C++20/ggml-vulkan Moonshine Streaming STT");
        const char * mdl_name = state.stt_is_cohere
            ? "cohere-transcribe-2.0"
            : (state.stt_is_whisper ? "whisper-gguf" : "moonshine-streaming-medium");
        const char * mdl_desc = state.stt_is_cohere
            ? (state.has_lazy_whisper()
                ? "Cohere Transcribe 2.0 (14 langs) + Lazy Whisper Turbo (BS/HR/SR/RO + 99 langs)"
                : "Cohere Transcribe 2.0 (14 languages, Vulkan)")
            : (state.stt_is_whisper ? "Whisper Multilingual GGUF (99 languages)" : "Moonshine Streaming Medium (Vulkan)");
        const char * mdl_langs = (state.stt_is_cohere && state.has_lazy_whisper()) || state.stt_is_whisper
            ? "[\"en\",\"fr\",\"bs\",\"hr\",\"sr\",\"es\",\"it\",\"de\",\"pt\",\"ar\",\"ro\",\"pl\",\"nl\",\"el\",\"zh\",\"ja\",\"ko\",\"vi\",\"ru\",\"uk\",\"tr\",\"he\",\"fa\",\"ur\",\"hi\",\"th\",\"sv\",\"cs\",\"sk\",\"hu\",\"bg\",\"sl\",\"mk\"]"
            : (state.stt_is_cohere
                ? "[\"en\",\"fr\",\"es\",\"it\",\"de\",\"pt\",\"ar\",\"pl\",\"nl\",\"el\",\"zh\",\"ja\",\"ko\",\"vi\"]"
                : "[\"en\"]");
        js << "\"asr\":[{\"name\":\"llama-voice.cpp-stt\",\"description\":\"" << stt_desc << "\","
           << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
           << "\"installed\":true,\"version\":\"0.7.0\","
           << "\"supports_transcript_streaming\":false,"
           << "\"requires_external_vad\":" << (ext_vad ? "true" : "false") << ","
           << "\"prefers_auto_gain_enabled\":true,"
           << "\"prefers_noise_reduction_enabled\":true,"
           << "\"models\":[{\"name\":\"" << mdl_name << "\","
           << "\"description\":\"" << mdl_desc << "\","
           << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
           << "\"installed\":true,\"version\":\"1.0\",\"languages\":" << mdl_langs << "}]}]";
        need_comma = true;
    }
    if (((role_mask & kWyoWake) != 0) && state.has_wake()) {
        if (need_comma) js << ",";
        js << "\"wake\":[{\"name\":\"llama-voice.cpp-wake\",\"description\":\"Native C++20 openWakeWord GGUF Engine\","
           << "\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
           << "\"installed\":true,\"version\":\"0.1.0\",\"models\":[";
        bool first = true;
        for (const auto & wm : state.wake.models()) {
            if (!first) js << ",";
            first = false;
            js << "{\"name\":\"" << json_escape(wm.name)
               << "\",\"description\":\"" << json_escape(wm.phrase)
               << "\",\"phrase\":\"" << json_escape(wm.phrase)
               << "\",\"attribution\":{\"name\":\"ArifiLabs\",\"url\":\"https://github.com/ArifiLabs/llama-voice.cpp\"},"
               << "\"installed\":true,\"version\":\"0.1.0\",\"languages\":[\"en\"]}";
        }
        js << "]}]";
    }
    js << "}";
    return js.str();
}

void handle_wyoming_client(SocketHandle fd, ServerState & state, uint32_t role_mask = kWyoAll) {
    const bool wyo_48k   = state.tts_restore_48k && state.tts_restore_enabled && state.has_restorer() &&
                           ((role_mask & kWyoReverb) != 0);
    const uint32_t rate  = wyo_48k ? 48000u : 24000u;
    const size_t chunk_b = 4096;
    // Hold 200 ms of trailing audio across Wyoming clauses so inter-clause boundaries crossfade
    // room ambiance seamlessly (40 ms equal-power cosine, zero digital-zero cliff) and only the
    // final utterance tail gets a smooth 120-200 ms raised-cosine dissolve into silence.
    const size_t wyo_tail_hold_n = static_cast<size_t>((static_cast<uint64_t>(rate) * 200u) / 1000u);
    const size_t wyo_xfade_n     = static_cast<size_t>((static_cast<uint64_t>(rate) * 40u) / 1000u);
    std::vector<int16_t> wyo_tail_hold;

    bool                         audio_started = false;
    const bool                   wyo_has_tts   = (role_mask & (kWyoReverb | kWyoKale)) != 0;
    const std::string            port_def_voice = !wyo_has_tts
        ? std::string{}
        : (((role_mask & kWyoKale) != 0 && (role_mask & kWyoReverb) == 0 && state.has_kale() && !state.kale.voices().empty())
               ? (!state.kale_default_voice.empty() ? state.kale_default_voice : state.kale.voices()[0].name)
               : state.get_default_voice());
    std::string                  voice_name    = port_def_voice;
    std::string                  wyo_active_mood;
    std::string                  wyo_active_expr;
    std::string                  wyo_active_lang;
    std::string                  wyo_active_instruct;
    bool                         wyo_reply_breeze = false;
    int                          wyo_reply_seed   = 0;
    llama_voice::WyomingTtsState wyo_tts;

    // ASR accumulation state (Wyoming Transcribe -> AudioStart -> AudioChunk* -> AudioStop -> Transcript)
    bool                 asr_active     = false;
    bool                 filter_acq     = false;
    bool                 iso_acq        = false;
    bool                 dpdf_coupled   = false;
    bool                 stt_stream_acq = false;
    uint32_t             asr_rate       = 16000;
    uint32_t             asr_width  = 2;
    uint32_t             asr_ch     = 1;
    std::vector<float>   asr_samples;
    std::vector<float>   asr_clean_samples;
    std::vector<int16_t> asr_pcm16; // 16 kHz mono PCM16 when streaming audio filter is active
    llama_voice::DpdfNetModel::StatePtr wyo_dpdf_state; // Isolated per-connection CPU DPDFNet state (0 VRAM, lock-free!)
    llama_voice::SileroVadModel::State  asr_vad_state;
    std::array<llama_voice::SileroVadModel::State, 3> asr_vad_phase_states; // +8/+16/+24 ms 4-phase Silero VAD (0 VRAM, INC-033)
    std::array<float, 512>              asr_vad_prev_frame{};
    bool                                asr_vad_has_prev_frame = false;
    llama_voice::WyomingEosTracker      asr_eos;
    std::vector<float>                  asr_vad_buf;
    std::vector<float>                  asr_vad_preroll;
    bool                                asr_vad_in_speech   = false;
    int                                 asr_vad_hangover    = 0;
    int                                 asr_vad_speech_cnt  = 0;
    int                                 asr_vad_soft_cnt    = 0;
    float                               asr_vad_max_prob    = 0.0f;
    size_t                              asr_stt_pushed      = 0;
    bool                                has_smart_peek_res  = false;
    llama_voice::MoonshineResult        smart_peek_res;

    std::vector<int16_t> pending_wake_preroll;
    std::string          pending_wake_handoff_text;
    float                pending_wake_handoff_lp       = -10.0f;
    bool                 pending_wake_handoff_has_cmd  = false;
    bool                 pending_wake_handoff_inc_wake = false;
    bool                 asr_first_chunk               = true;
    bool                 asr_had_wake_preroll          = false;
    bool                 asr_preroll_includes_wake     = false;
    int                  asr_preroll_speech_cnt        = 0;
    bool                 asr_post_preroll_speech       = false;
    int                  asr_handoff_ms_cur            = 0;
    bool                 asr_has_cmd_cur               = false;
    llama_voice::SrotaTurnStream wyo_srota_stream;
    bool                 wyo_srota_fed_preroll         = false;
    int                  wyo_srota_last_eval_sil_ms    = -1;
    float                wyo_srota_last_eot            = 0.0f;
    std::string          asr_req_lang;
    llama_voice::SpeakerLeaveTracker asr_spk_leave;
    std::vector<float>   asr_wake_ref_emb;
    std::string          asr_wake_ref_name;
    size_t               asr_spk_leave_next_check = 0;
    bool                 asr_spk_leave_trimmed    = false;
    bool                 asr_has_direct_wake      = false;
    bool                 asr_is_cont_followup     = false;
    bool                 asr_vl_has_snap          = false;
    llama_voice::VoxLockEnrollment asr_vl_enr_snap;
    std::vector<float>   asr_vl_ref_snap;
    std::string          asr_vl_spk_snap;
    bool                 asr_vl_head_rescued      = false;

    // Wake-word streaming state (Wyoming Detect -> AudioStart -> AudioChunk* -> Detection / NotDetected)
    bool                                          wake_active          = false;
    bool                                          wake_detected        = false;
    bool                                          wake_handoff_capture = false;
    uint32_t                                      wake_rate            = 16000;
    uint32_t                                      wake_width           = 2;
    uint32_t                                      wake_ch              = 1;
    std::unique_ptr<llama_voice::WakeWordSession> wake_sess;
    std::string wake_primary_name;
    std::vector<int16_t> wake_batch_pcm;
    wake_batch_pcm.reserve(2560);
    std::unique_ptr<llama_voice::dsp::AcousticEchoCanceller> wyo_wake_aec;
    std::unique_ptr<llama_voice::dsp::AcousticEchoCanceller> wyo_asr_aec;
    uint64_t wyo_wake_aec_cursor = llama_voice::dsp::PlaybackRefRing::kCursorAuto;
    uint64_t wyo_asr_aec_cursor  = llama_voice::dsp::PlaybackRefRing::kCursorAuto;
    if (state.aec_enabled) {
        wyo_wake_aec = std::make_unique<llama_voice::dsp::AcousticEchoCanceller>(state.aec_cfg);
        wyo_asr_aec  = std::make_unique<llama_voice::dsp::AcousticEchoCanceller>(state.aec_cfg);
    }
    std::unique_ptr<llama_voice::dsp::MultiMicBeamformer> wyo_wake_bf;
    std::unique_ptr<llama_voice::dsp::MultiMicBeamformer> wyo_asr_bf;
    std::unique_ptr<llama_voice::dsp::OnlineDereverberator> wyo_wake_dereverb;
    std::unique_ptr<llama_voice::dsp::OnlineDereverberator> wyo_asr_dereverb;
    if (state.dereverb_enabled) {
        auto dcfg = state.dereverb_cfg;
        dcfg.sample_rate = 16000;
        wyo_wake_dereverb = std::make_unique<llama_voice::dsp::OnlineDereverberator>(dcfg);
        wyo_asr_dereverb  = std::make_unique<llama_voice::dsp::OnlineDereverberator>(dcfg);
    }

    // Smart Zero-Wake Follow-Up Mode state (active ONLY during the post-TTS follow-up window; 0 ms outside!)
    llama_voice::SileroVadModel::State fu_vad_state;
    std::vector<float>                 fu_vad_buf;
    std::vector<int16_t>               fu_preroll_pcm;
    std::vector<int16_t>               fu_speech_pcm;
    bool                               fu_in_speech     = false;
    int                                fu_speech_chunks = 0;
    int                                fu_sil_chunks    = 0;
    int64_t                            fu_cooldown_until_ms = 0;
    auto reset_followup_vad = [&]() {
        fu_vad_state.reset();
        fu_vad_buf.clear();
        fu_preroll_pcm.clear();
        fu_speech_pcm.clear();
        fu_in_speech     = false;
        fu_speech_chunks = 0;
        fu_sil_chunks    = 0;
    };

    // Stage-1B VAD-Gated Acoustic Wake Spotter state (0 VRAM Silero VAD -> 49 ms Moonshine on post-pause onset)
    llama_voice::SileroVadModel::State vs_vad_state;
    llama_voice::SileroVadModel::State vs_vad_raw_state;
    std::vector<float>                 vs_vad_buf;
    std::vector<float>                 vs_vad_raw_buf;
    std::vector<float>                 vs_preroll_clean;
    std::vector<float>                 vs_speech_clean;
    std::vector<int16_t>               vs_preroll_raw;
    std::vector<int16_t>               vs_speech_raw;
    bool                               vs_capturing         = false;
    int                                vs_pre_sil_chunks    = 8; // armed at stream start
    int                                vs_pre_blip_chunks   = 0; // isolated 32ms fan-blip tolerance
    int                                vs_speech_chunks     = 0;
    int                                vs_sil_chunks        = 0;
    int                                vs_raw_cont_speech   = 0; // continuous raw-VAD fan-saturation guard
    int64_t                            vs_cooldown_until_ms = 0;
    size_t                             vs_prev_dpdf_total   = 0;
    float                              vs_bg_rms_ema        = 0.0f;
    const bool                         vs_debug             = (std::getenv("LLAMA_VOICE_WAKE_DEBUG") != nullptr);
    auto reset_vad_spotter = [&](bool keep_armed) {
        vs_vad_buf.clear();
        vs_vad_raw_buf.clear();
        vs_preroll_clean.clear();
        vs_speech_clean.clear();
        vs_preroll_raw.clear();
        vs_speech_raw.clear();
        vs_capturing       = false;
        vs_pre_blip_chunks = 0;
        vs_speech_chunks   = 0;
        vs_sil_chunks      = 0;
        vs_raw_cont_speech = 0;
        vs_pre_sil_chunks  = keep_armed ? 6 : 0;
    };

    // Shared VAD-SPOTTER detection + lossless one-breath wake-to-ASR handoff helper (used by both
    // live chunk processing and audio-stop eos-flush so one-breath commands are NEVER truncated!).
    auto emit_vad_spotter_detection = [&](const std::string & vs_model, const WakeVerifyResult & vver, int64_t now_ts, bool is_eos_flush) -> bool {
        state.wake_vad_rescued.fetch_add(1);
        if (wake_sess) wake_sess->mark_triggered(vs_model);
        wake_detected = true;
        if (state.wake_preroll_ms > 0) {
            const std::string & handoff_stt = !vver.full_stt_text.empty() ? vver.full_stt_text : vver.stt_text;
            const std::string stripped_cmd  = llama_voice::strip_leading_wake_phrase(
                handoff_stt, vs_model, state.wake_custom_phrases);
            const bool confirmed_pure_wake  = !handoff_stt.empty() && stripped_cmd.empty();

            bool vs_inc_wake = false;
            auto vs_handoff = llama_voice::extract_one_breath_wake_handoff(
                vs_speech_raw, handoff_stt, vs_model, /*settle_delay_ms=*/0,
                state.wake_preroll_ms, /*is_vad_spotter=*/true, /*is_weak_or_nearmiss=*/true,
                state.wake_custom_phrases, &vs_inc_wake);
            bool vs_is_one_breath_cmd = !vs_handoff.empty();

            // Continuous unbroken speech past ~1.15 s (e.g. hitting the 52-frame burst cap mid-command)
            // without a confirmed pure wake word: preserve the FULL captured speech buffer (up to 4.0 s)
            // instead of chopping down to 380 ms (INC-036)!
            if (vs_handoff.empty() && !confirmed_pure_wake &&
                vs_speech_chunks >= 36 && vs_sil_chunks < 4 && !vs_speech_raw.empty()) {
                constexpr size_t kMaxHandoffSamp = 64000; // 4.0 s @ 16 kHz
                const size_t off = (vs_speech_raw.size() > kMaxHandoffSamp)
                    ? (vs_speech_raw.size() - kMaxHandoffSamp) : 0;
                vs_handoff.assign(vs_speech_raw.begin() + static_cast<std::ptrdiff_t>(off), vs_speech_raw.end());
                vs_is_one_breath_cmd = true;
                vs_inc_wake          = true;
            } else if (vs_handoff.empty() && vs_sil_chunks < 4 && vs_speech_raw.size() > 16000) {
                const size_t tail_samp = std::min<size_t>(
                    vs_speech_raw.size() - 12000,
                    static_cast<size_t>(std::min(state.wake_preroll_ms, 380)) * 16u);
                vs_handoff.assign(
                    vs_speech_raw.end() - static_cast<std::ptrdiff_t>(tail_samp),
                    vs_speech_raw.end());
            }

            int  vs_handoff_ms_log = 0;
            bool vs_has_cmd_log    = false;
            if (vs_is_one_breath_cmd && !vs_handoff.empty()) {
                const std::string verified_cmd = (!stripped_cmd.empty() && stripped_cmd != handoff_stt)
                    ? stripped_cmd : std::string{};
                state.seed_wake_handoff_pcm16(vs_handoff, verified_cmd, vver.stt_logprob, /*has_cmd=*/true, /*includes_wake=*/vs_inc_wake);
                vs_handoff_ms_log = static_cast<int>(vs_handoff.size() / 16u);
                vs_has_cmd_log    = true;
            } else {
                state.begin_wake_handoff_capture(vs_handoff, /*has_cmd=*/false, /*includes_wake=*/false);
                vs_handoff_ms_log = static_cast<int>(vs_handoff.size() / 16u);
            }
            wake_handoff_capture = true;
            state.record_wake_state(0.50f, vver.verified_owner, vver.speaker, vver.speaker_cos, vs_model, "vad_spotter", vver.speaker_emb);
            state.record_wake_voxlock_ref(vver.verified_owner ? vver.speaker : "unknown", vs_speech_raw, vs_speech_clean);
            llama_voice::WakeWordDetection vdet;
            vdet.model         = vs_model;
            vdet.probability   = 0.50f;
            vdet.from_dpdfnet  = wake_sess && wake_sess->has_dpdfnet_branch();
            vdet.from_filtered = vdet.from_dpdfnet;
            vdet.is_nearmiss   = true;
            state.log_wake_detection(vdet, vs_speech_raw, &vver);
            {
                llama_voice::WakeAsrTurnRecord trec;
                trec.time          = ServerState::current_local_iso_time();
                trec.kind          = "wake";
                trec.model         = vs_model;
                trec.source        = is_eos_flush ? "vad_spotter+eos" : "vad_spotter";
                trec.accepted      = true;
                trec.reason        = vver.reason;
                trec.peak          = 0.50f;
                trec.speaker       = vver.speaker;
                trec.speaker_cos   = vver.speaker_cos;
                trec.wake_stt      = vver.stt_text;
                trec.handoff_ms    = vs_handoff_ms_log;
                trec.has_cmd       = vs_has_cmd_log;
                trec.avg_logprob   = vver.stt_logprob;
                trec.total_ms      = vver.ms;
                trec.custom_phrase = !state.wake_custom_phrases.empty() &&
                                     vver.reason.find("custom") != std::string::npos;
                state.wake_asr_log.record(std::move(trec));
            }
        } else {
            state.record_wake_state(0.50f, vver.verified_owner, vver.speaker, vver.speaker_cos, vs_model, "vad_spotter", vver.speaker_emb);
            state.record_wake_voxlock_ref(vver.verified_owner ? vver.speaker : "unknown", vs_speech_raw, vs_speech_clean);
            llama_voice::WakeWordDetection vdet;
            vdet.model         = vs_model;
            vdet.probability   = 0.50f;
            vdet.from_dpdfnet  = wake_sess && wake_sess->has_dpdfnet_branch();
            vdet.from_filtered = vdet.from_dpdfnet;
            vdet.is_nearmiss   = true;
            state.log_wake_detection(vdet, vs_speech_raw, &vver);
            {
                llama_voice::WakeAsrTurnRecord trec;
                trec.time          = ServerState::current_local_iso_time();
                trec.kind          = "wake";
                trec.model         = vs_model;
                trec.source        = is_eos_flush ? "vad_spotter+eos" : "vad_spotter";
                trec.accepted      = true;
                trec.reason        = vver.reason;
                trec.peak          = 0.50f;
                trec.speaker       = vver.speaker;
                trec.speaker_cos   = vver.speaker_cos;
                trec.wake_stt      = vver.stt_text;
                trec.avg_logprob   = vver.stt_logprob;
                trec.total_ms      = vver.ms;
                trec.custom_phrase = !state.wake_custom_phrases.empty() &&
                                     vver.reason.find("custom") != std::string::npos;
                state.wake_asr_log.record(std::move(trec));
            }
        }
        char vjson[256];
        std::snprintf(vjson, sizeof(vjson), "{\"name\":\"%s\",\"timestamp\":%lld}",
                      json_escape(vs_model).c_str(), static_cast<long long>(now_ts));
        std::fprintf(stderr,
                     "[Wyoming Wake] VAD-SPOTTER DETECTED %s (%sspk=%s:%.2f, lp=%.2f, stt=%s, %.1f ms)\n",
                     vs_model.c_str(), is_eos_flush ? "eos-flush, " : "",
                     vver.speaker.c_str(), vver.speaker_cos,
                     vver.stt_logprob, vver.stt_text.c_str(), vver.ms);
        reset_vad_spotter(false);
        if (!is_eos_flush) {
            vs_cooldown_until_ms = now_ts + static_cast<int64_t>(state.wake_cfg.refractory_seconds * 1000.0f);
        }
        state.trigger_wake_prewarm();
        return wyoming_write_event(fd, "detection", vjson);
    };

    auto release_asr_filter = [&]() {
        if (filter_acq && state.audio_filter) {
            state.audio_filter->release();
            filter_acq = false;
        }
        if (iso_acq) {
            state.iso_stream_release();
            iso_acq = false;
        }
        dpdf_coupled = false;
        if (stt_stream_acq) {
            state.stt_stream_release();
            stt_stream_acq = false;
        }
    };

    // Neural Prosodic End-of-Turn helper on Wyoming ASR (Engine #16 Srota-Turn, 0 VRAM under --aux-cpu).
    // Evaluates during trailing silence pauses (>= 288 ms) every 160 ms: when prosody indicates turn
    // completion, runs a single semantic peek (zero double-STT if complete!) and closes ~500-1,450 ms
    // faster than fixed 850/1150/1800 ms timers; on mid-thought pauses (low P(EoT)), extends patience
    // smoothly without wasting an STT peek. Kill-switch: GGML_ARIFI_WYOMING_SROTA_EOS=0.
    static const bool wyo_srota_eos_enabled = []() {
        const char * e = std::getenv("GGML_ARIFI_WYOMING_SROTA_EOS");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    static const float wyo_srota_fire_thresh = []() {
        if (const char * e = std::getenv("GGML_ARIFI_WYOMING_SROTA_THRESH")) {
            const float v = std::strtof(e, nullptr);
            if (v >= 0.05f && v <= 0.95f) return v;
        }
        return 0.16f;
    }();

    auto maybe_run_srota_eos = [&]() {
        if (!wyo_srota_eos_enabled || !state.has_srota_turn() || !state.wyoming_server_vad_active()) return;
        if (asr_eos.trailing_silence_ms() == 0) {
            wyo_srota_last_eval_sil_ms = -1;
            return;
        }
        if (!wyo_srota_stream.ready() || !asr_eos.ready_for_srota_eval(/*min_sil_ms=*/288, /*min_cmd_ms=*/480)) return;
        const int sil_ms = asr_eos.trailing_silence_ms();
        if (wyo_srota_last_eval_sil_ms >= 0 && (sil_ms - wyo_srota_last_eval_sil_ms) < 160) return;
        wyo_srota_last_eval_sil_ms = sil_ms;

        llama_voice::SrotaTurnResult sres;
        {
            std::lock_guard<std::mutex> lk(state.use_gpu_for_srota_turn() ? state.synth_mu : state.srota_turn_mu);
            sres = wyo_srota_stream.evaluate(state.srota_turn, state.srota_turn_va_hint);
        }
        if (sres.n_frames <= 0) return;
        const float p_eot = sres.latest_user_eot();
        wyo_srota_last_eot = p_eot;

        if (p_eot >= wyo_srota_fire_thresh && stt_stream_acq && asr_stt_pushed >= 320) {
            auto pres = state.stt_stream_peek_locked(32);
            const std::string pnorm = state.transcript_rules.normalize(pres.text);
            std::string cmd_norm = pnorm;
            if (!cmd_norm.empty() && asr_had_wake_preroll) {
                const std::string wmodel = state.get_recent_wake_model(15.0);
                if (!wmodel.empty()) {
                    cmd_norm = llama_voice::strip_leading_wake_phrase(cmd_norm, wmodel, state.wake_custom_phrases, /*from_wake_preroll=*/true);
                }
            }
            const bool early_preroll_filler = asr_had_wake_preroll &&
                asr_eos.live_ms() < 1200 &&
                llama_voice::WyomingEosTracker::is_wake_preroll_filler_text(cmd_norm);
            const bool complete = !early_preroll_filler && !cmd_norm.empty() &&
                llama_voice::StreamChunker::is_utterance_complete(cmd_norm);
            const auto dec = asr_eos.on_srota_eot_result(
                p_eot, /*semantic_checked=*/true, complete,
                wyo_srota_fire_thresh, /*solo_fire_thresh=*/0.48f, /*hold_thresh=*/0.10f);
            if (dec == llama_voice::WyomingEosDecision::kSrotaSpeechEnded) {
                smart_peek_res     = std::move(pres);
                has_smart_peek_res = true;
                std::fprintf(stderr,
                             "[Wyoming ASR] srota-eos closed (p_eot=%.2f, sil=%dms, srota=%.1f ms, peek=%.1f ms): \"%s\"\n",
                             p_eot, sil_ms, sres.total_ms, smart_peek_res.total_ms, pnorm.c_str());
            } else {
                std::fprintf(stderr,
                             "[Wyoming ASR] srota-eos %s (p_eot=%.2f, \"%s\", sil=%dms, srota=%.1f ms, peek=%.1f ms) -> patience %d ms\n",
                             early_preroll_filler ? "preroll-filler-hold" : "semantic-dangling",
                             p_eot, pnorm.c_str(), sil_ms, sres.total_ms, pres.total_ms, asr_eos.active_eos_silence_ms());
            }
        } else {
            const auto dec = asr_eos.on_srota_eot_result(
                p_eot, /*semantic_checked=*/false, false,
                wyo_srota_fire_thresh, /*solo_fire_thresh=*/0.48f, /*hold_thresh=*/0.10f);
            if (dec == llama_voice::WyomingEosDecision::kSrotaSpeechEnded) {
                std::fprintf(stderr, "[Wyoming ASR] srota-eos solo-closed (p_eot=%.2f, sil=%dms, srota=%.1f ms)\n",
                             p_eot, sil_ms, sres.total_ms);
            }
        }
    };

    // Adaptive Semantic Smart-EOS single-peek helper: runs at most once per silence pause
    // (~448 ms trailing silence) on incremental Moonshine streaming with ZERO double-STT!
    auto maybe_run_smart_eos_peek = [&]() {
        if (!state.wyoming_smart_eos_active() || !stt_stream_acq || !asr_eos.ready_for_smart_peek()) return;
        if (asr_stt_pushed < 320) {
            (void) asr_eos.on_smart_peek_result(false);
            return;
        }
        auto pres = state.stt_stream_peek_locked(32);
        const std::string pnorm = state.transcript_rules.normalize(pres.text);
        std::string cmd_norm = pnorm;
        if (!cmd_norm.empty() && asr_had_wake_preroll) {
            const std::string wmodel = state.get_recent_wake_model(15.0);
            if (!wmodel.empty()) {
                cmd_norm = llama_voice::strip_leading_wake_phrase(cmd_norm, wmodel, state.wake_custom_phrases, /*from_wake_preroll=*/true);
            }
        }
        const bool early_preroll_filler = asr_had_wake_preroll &&
            asr_eos.live_ms() < 1200 &&
            llama_voice::WyomingEosTracker::is_wake_preroll_filler_text(cmd_norm);
        const bool complete = !early_preroll_filler && !cmd_norm.empty() &&
            llama_voice::StreamChunker::is_utterance_complete(cmd_norm);
        const auto sdec = asr_eos.on_smart_peek_result(complete);
        if (sdec == llama_voice::WyomingEosDecision::kSmartSpeechEnded) {
            smart_peek_res     = std::move(pres);
            has_smart_peek_res = true;
        } else {
            std::fprintf(stderr, "[Wyoming ASR] smart-eos %s (\"%s\", live=%dms, %.1f ms) -> extending patience to %d ms\n",
                         early_preroll_filler ? "preroll-filler-hold" : "dangling",
                         pnorm.c_str(), asr_eos.live_ms(), pres.total_ms, asr_eos.active_eos_silence_ms());
        }
    };

    // 4-phase (0, +8, +16, +24 ms / +128-sample stride) Silero VAD v5 evaluator with optional bounded
    // quiet-speech boost (<= 2.5x on post-DPDFNet VAD copy ONLY, never touching STT audio).
    // Eliminates the 32 ms Silero VAD phase cliff on far-field/off-axis speech (INC-033, 0 VRAM, ~72 us/frame).
    auto eval_asr_vad_frame = [&](std::span<const float> frame, bool allow_quiet_boost) -> float {
        static const bool quad_enabled = []() {
            const char * e = std::getenv("GGML_ARIFI_ASR_VAD_DUAL");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        constexpr size_t kWin  = llama_voice::SileroVadModel::kWindowSamples; // 512 (32 ms)
        constexpr size_t kStep = kWin / 4;                                    // 128 (8 ms)
        auto score_win = [&](const float * src, llama_voice::SileroVadModel::State & st) -> float {
            if (!allow_quiet_boost) {
                return state.vad.process_chunk(std::span<const float>(src, kWin), st);
            }
            double sq = 0.0;
            for (size_t i = 0; i < kWin; ++i) sq += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(kWin)));
            const float g   = std::clamp(0.10f / std::max(rms, 0.01f), 1.0f, 2.5f);
            if (g <= 1.02f) {
                return state.vad.process_chunk(std::span<const float>(src, kWin), st);
            }
            std::array<float, kWin> boosted{};
            for (size_t i = 0; i < kWin; ++i) boosted[i] = std::clamp(src[i] * g, -1.0f, 1.0f);
            return state.vad.process_chunk(boosted, st);
        };

        float prob = score_win(frame.data(), asr_vad_state);
        if (quad_enabled) {
            if (asr_vad_has_prev_frame) {
                for (size_t k = 0; k < 3; ++k) {
                    const size_t off = (k + 1) * kStep; // [off..512) from prev + [0..off) from curr
                    std::array<float, kWin> shifted{};
                    std::memcpy(shifted.data(), asr_vad_prev_frame.data() + off, (kWin - off) * sizeof(float));
                    std::memcpy(shifted.data() + (kWin - off), frame.data(), off * sizeof(float));
                    const float p_k = score_win(shifted.data(), asr_vad_phase_states[k]);
                    if (p_k > prob) prob = p_k;
                }
            }
            std::memcpy(asr_vad_prev_frame.data(), frame.data(), kWin * sizeof(float));
            asr_vad_has_prev_frame = true;
        }
        return prob;
    };

    // Feed cleaned 16 kHz audio through real-time Silero VAD v5 (0 VRAM) into incremental Moonshine
    // streaming and server-side End-of-Speech (Wyoming `requires_external_vad: false`):
    // - Buffers 320 ms pre-roll so the first consonant is never clipped.
    // - Uses Schmitt-trigger hysteresis (start = vad_threshold, continue = 0.60 * vad_threshold).
    // - Feeds WyomingEosTracker (+ Adaptive Semantic Smart-EOS) so HA never relies on stale MicroVad carryover.
    auto feed_coupled_asr_audio = [&](std::span<const float> clean_16k) {
        if (clean_16k.empty()) return;
        asr_clean_samples.insert(asr_clean_samples.end(), clean_16k.begin(), clean_16k.end());
        if (!state.has_vad()) {
            if (stt_stream_acq) {
                state.stt_stream_push_locked(clean_16k);
                asr_stt_pushed += clean_16k.size();
            }
            return;
        }
        if (!stt_stream_acq && !state.wyoming_server_vad_active()) return;
        asr_vad_buf.insert(asr_vad_buf.end(), clean_16k.begin(), clean_16k.end());
        constexpr size_t kWin = llama_voice::SileroVadModel::kWindowSamples; // 512 (32 ms)
        static const size_t kPreRoll = []() -> size_t {
            if (const char * e = std::getenv("GGML_ARIFI_ASR_PREROLL_MS")) {
                const int ms = std::atoi(e);
                if (ms >= 128 && ms <= 1024) return static_cast<size_t>(ms) * 16u;
            }
            return 5120u; // 320 ms pre-roll (keeps opening consonants intact while excluding wake-gap bumps, INC-038)
        }();
        const float cont_thresh   = std::max(0.15f, state.vad_threshold * 0.60f);
        size_t pos = 0;
        while (pos + kWin <= asr_vad_buf.size()) {
            std::span<const float> frame(asr_vad_buf.data() + pos, kWin);
            const float prob = eval_asr_vad_frame(frame, /*allow_quiet_boost=*/true);
            if (prob > asr_vad_max_prob) asr_vad_max_prob = prob;
            if (prob >= cont_thresh) ++asr_vad_soft_cnt;
            const float push_thresh = asr_vad_in_speech ? cont_thresh : state.vad_threshold;
            if (prob >= push_thresh) {
                if (!asr_vad_in_speech && !asr_vad_preroll.empty()) {
                    if (wyo_srota_eos_enabled && state.has_srota_turn() && !wyo_srota_fed_preroll) {
                        wyo_srota_stream.push_audio(asr_vad_preroll, {}, false);
                        wyo_srota_fed_preroll = true;
                    }
                    if (stt_stream_acq) {
                        state.stt_stream_push_locked(asr_vad_preroll);
                        asr_stt_pushed += asr_vad_preroll.size();
                    }
                    asr_vad_preroll.clear();
                }
                if (wyo_srota_eos_enabled && state.has_srota_turn()) {
                    wyo_srota_fed_preroll = true;
                }
                asr_vad_in_speech = true;
                asr_vad_hangover  = 16; // 512 ms trailing silence tail (trims dead silence from Moonshine encoder!)
                ++asr_vad_speech_cnt;
                if (stt_stream_acq) {
                    state.stt_stream_push_locked(frame);
                    asr_stt_pushed += kWin;
                }
            } else if (asr_vad_in_speech && asr_vad_hangover > 0) {
                --asr_vad_hangover;
                if (stt_stream_acq) {
                    state.stt_stream_push_locked(frame);
                    asr_stt_pushed += kWin;
                }
                if (asr_vad_hangover == 0) {
                    asr_vad_in_speech = false;
                    asr_vad_preroll.clear();
                }
            } else {
                asr_vad_preroll.insert(asr_vad_preroll.end(), frame.begin(), frame.end());
                if (asr_vad_preroll.size() > kPreRoll) {
                    asr_vad_preroll.erase(asr_vad_preroll.begin(),
                                          asr_vad_preroll.begin() + static_cast<std::ptrdiff_t>(asr_vad_preroll.size() - kPreRoll));
                }
            }
            if (wyo_srota_eos_enabled && state.has_srota_turn() && wyo_srota_fed_preroll) {
                wyo_srota_stream.push_audio(frame, {}, false);
            }
            pos += kWin;
            if (state.wyoming_server_vad_active()) {
                (void) asr_eos.feed_prob(prob);
                maybe_run_srota_eos();
                if (asr_eos.finished()) break;
                maybe_run_smart_eos_peek();
                if (asr_eos.finished()) break;
            }
        }
        if (pos > 0) {
            asr_vad_buf.erase(asr_vad_buf.begin(), asr_vad_buf.begin() + static_cast<std::ptrdiff_t>(pos));
        }
    };

    // Uncoupled fallback EOS tracker when --vad is loaded without --audio-filter-model (DPDFNet).
    auto feed_uncoupled_asr_eos = [&](std::span<const float> raw_16k) {
        if (raw_16k.empty() || !state.wyoming_server_vad_active()) return;
        asr_vad_buf.insert(asr_vad_buf.end(), raw_16k.begin(), raw_16k.end());
        constexpr size_t kWin = llama_voice::SileroVadModel::kWindowSamples;
        size_t pos = 0;
        while (pos + kWin <= asr_vad_buf.size()) {
            std::span<const float> frame(asr_vad_buf.data() + pos, kWin);
            const float prob = eval_asr_vad_frame(frame, /*allow_quiet_boost=*/false);
            if (prob > asr_vad_max_prob) asr_vad_max_prob = prob;
            if (prob >= std::max(0.15f, state.vad_threshold * 0.60f)) ++asr_vad_soft_cnt;
            if (prob >= state.vad_threshold) ++asr_vad_speech_cnt;
            if (wyo_srota_eos_enabled && state.has_srota_turn()) {
                if (prob >= state.vad_threshold || asr_eos.in_command()) wyo_srota_fed_preroll = true;
                if (wyo_srota_fed_preroll) wyo_srota_stream.push_audio(frame, {}, false);
            }
            (void) asr_eos.feed_prob(prob);
            maybe_run_srota_eos();
            if (!asr_eos.finished()) maybe_run_smart_eos_peek();
            pos += kWin;
            if (asr_eos.finished()) break;
        }
        if (pos > 0) {
            asr_vad_buf.erase(asr_vad_buf.begin(), asr_vad_buf.begin() + static_cast<std::ptrdiff_t>(pos));
        }
    };

    auto finalize_wyoming_asr = [&](const char * eos_reason, bool force_no_speech) -> bool {
        asr_active = false;
        std::string transcript;
        if (state.has_stt() && !asr_samples.empty()) {
            const auto t_asr0 = std::chrono::steady_clock::now();
            bool used_filter = false;
            bool used_stream = false;
            bool used_smart_peek = false;
            bool vad_no_speech = force_no_speech;
            double filter_ms = 0.0;
            std::vector<float> raw_asr_backup;
            llama_voice::MoonshineResult res;
            if (force_no_speech) {
                has_smart_peek_res = false;
                release_asr_filter();
                res.audio_s = static_cast<double>(asr_samples.size()) / static_cast<double>(asr_rate > 0 ? asr_rate : 16000);
            } else if (has_smart_peek_res) {
                // Adaptive Smart-EOS already decoded the complete utterance on the exact silence
                // threshold — commit immediately with ZERO double-STT!
                has_smart_peek_res = false;
                if (dpdf_coupled) {
                    if (state.audio_filter_adaptive && state.isolator_is_dpdfnet && state.dpdfnet.is_loaded() &&
                        asr_rate == 16000 && asr_samples.size() >= 4800) {
                        raw_asr_backup = asr_samples;
                    }
                    dpdf_coupled = false;
                    used_filter  = true;
                }
                if (stt_stream_acq) {
                    state.stt_stream_release();
                    stt_stream_acq = false;
                }
                if (!asr_clean_samples.empty()) {
                    asr_samples = std::move(asr_clean_samples);
                    asr_rate    = 16000;
                }
                used_stream     = true;
                used_smart_peek = true;
                res             = std::move(smart_peek_res);
            } else if (dpdf_coupled) {
                if (!asr_spk_leave_trimmed) {
                    llama_voice::DpdfNetStats dp_st{};
                    auto tail = state.dpdfnet.stream_finish_pop_f32(*wyo_dpdf_state, state.audio_filter_blend, &dp_st);
                    filter_ms = dp_st.total_ms;
                    feed_coupled_asr_audio(tail);
                    if (stt_stream_acq && asr_vad_in_speech && !asr_vad_buf.empty()) {
                        state.stt_stream_push_locked(asr_vad_buf);
                        asr_stt_pushed += asr_vad_buf.size();
                        asr_vad_buf.clear();
                    }
                } else if (stt_stream_acq) {
                    // Streaming buffer already ingested non-speaker background tail; release & batch-transcribe trimmed clip.
                    state.stt_stream_release();
                    stt_stream_acq = false;
                }
                dpdf_coupled = false;
                used_filter  = true;
                if ((state.audio_filter_adaptive || state.wake_voxlock_active()) &&
                    state.isolator_is_dpdfnet && state.dpdfnet.is_loaded() &&
                    asr_rate == 16000 && asr_samples.size() >= 4800) {
                    raw_asr_backup = asr_samples;
                }
                if (!asr_clean_samples.empty()) {
                    asr_samples = std::move(asr_clean_samples);
                    asr_rate    = 16000;
                }
                if (state.has_vad() && asr_vad_speech_cnt == 0 && asr_vad_max_prob < 0.20f) {
                    // Zero human speech detected across entire turn -> instant reject, zero hallucination!
                    vad_no_speech = true;
                    if (stt_stream_acq) {
                        state.stt_stream_release();
                        stt_stream_acq = false;
                    }
                    res.audio_s = static_cast<double>(asr_samples.size()) / 16000.0;
                } else if (stt_stream_acq) {
                    // If very quiet whisper fell below vad_threshold (0.20 <= max_prob < thresh), feed full clip
                    if (asr_stt_pushed == 0 && !asr_samples.empty()) {
                        state.stt_stream_push_locked(asr_samples);
                        asr_stt_pushed = asr_samples.size();
                    }
                    stt_stream_acq = false;
                    used_stream    = true;
                    res            = state.stt_stream_finish_locked(asr_req_lang);
                } else {
                    res = state.transcribe_locked(asr_samples, asr_rate, 0, true, asr_req_lang);
                }
            } else if (stt_stream_acq) {
                stt_stream_acq = false;
                used_stream    = true;
                res            = state.stt_stream_finish_locked(asr_req_lang);
            } else {
                if (iso_acq && !asr_pcm16.empty()) {
                    llama_voice::VoiceIsolatorStats iso_st;
                    auto blended = state.iso_stream_finish_locked(&iso_st);
                    iso_acq = false;
                    filter_ms = iso_st.total_ms;
                    if (blended.size() == asr_pcm16.size()) {
                        used_filter = true;
                        asr_samples.resize(blended.size());
                        for (size_t i = 0; i < blended.size(); ++i) {
                            asr_samples[i] = static_cast<float>(blended[i]) / 32768.0f;
                        }
                        asr_rate = 16000;
                    }
                } else if (filter_acq && state.audio_filter && !asr_pcm16.empty()) {
                    std::vector<int16_t> blended;
                    used_filter = state.audio_filter->finish(asr_pcm16, blended);
                    release_asr_filter();
                    filter_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_asr0).count();
                    if (used_filter && blended.size() == asr_pcm16.size()) {
                        asr_samples.resize(blended.size());
                        for (size_t i = 0; i < blended.size(); ++i) {
                            asr_samples[i] = static_cast<float>(blended[i]) / 32768.0f;
                        }
                        asr_rate = 16000;
                    }
                } else {
                    release_asr_filter();
                }
                // Crop dead leading/trailing room noise using Silero VAD (applies to 1.2s+ clips, INC-038).
                static const bool asr_vad_trim_enabled = []() {
                    const char * e = std::getenv("GGML_ARIFI_ASR_VAD_TRIM");
                    return !(e && std::strcmp(e, "0") == 0);
                }();
                if (asr_vad_trim_enabled && state.has_vad() && asr_rate == 16000 && asr_samples.size() >= 19200) {
                    auto vst   = state.vad.make_state();
                    auto probs = state.vad.process_stream(asr_samples, vst);
                    const auto tb = llama_voice::compute_vad_speech_trim_bounds(
                        probs, asr_samples.size(), state.vad_threshold,
                        llama_voice::SileroVadModel::kWindowSamples,
                        /*min_clip_samples=*/19200, /*pre_pad_samples=*/5120,
                        /*post_pad_samples=*/8192, /*min_trim_samples=*/4000,
                        /*silence_floor=*/0.20f,
                        /*allow_trim_start=*/!(asr_had_wake_preroll && asr_has_cmd_cur));
                    if (tb.no_speech) {
                        vad_no_speech = true;
                        res.audio_s = static_cast<double>(asr_samples.size()) / 16000.0;
                    } else if (tb.trimmed) {
                        std::vector<float> trimmed(
                            asr_samples.begin() + static_cast<std::ptrdiff_t>(tb.start_sample),
                            asr_samples.begin() + static_cast<std::ptrdiff_t>(tb.end_sample));
                        asr_samples = std::move(trimmed);
                    }
                }
                if (!vad_no_speech) {
                    res = state.transcribe_locked(asr_samples, asr_rate, 0, true, asr_req_lang);
                }
            }
            // Post-EOS Speaker-Leave background-dialogue tail trim (INC-039):
            // Catches >= 4.0 s clips where background TV/YouTube continued after the waking speaker
            // finished (e.g., batch/client-stop or smart-eos before live speaker-leave fired).
            static const bool asr_spk_leave_enabled = []() {
                const char * e = std::getenv("GGML_ARIFI_ASR_SPEAKER_LEAVE");
                return !(e && std::strcmp(e, "0") == 0);
            }();
            if (asr_spk_leave_enabled && !vad_no_speech && !asr_spk_leave_trimmed &&
                state.has_speaker_id() && (!asr_wake_ref_emb.empty() || !asr_wake_ref_name.empty()) &&
                asr_rate == 16000) {
                const std::vector<float> & probe_audio = !raw_asr_backup.empty() ? raw_asr_backup : asr_samples;
                const auto & scfg = asr_spk_leave.config();
                if (probe_audio.size() >= std::max<size_t>(64000u, scfg.min_arm_samples)) {
                    auto calc_rms = [](std::span<const float> s) -> float {
                        if (s.empty()) return 0.0f;
                        double sq = 0.0;
                        for (float x : s) sq += static_cast<double>(x) * static_cast<double>(x);
                        return static_cast<float>(std::sqrt(sq / static_cast<double>(s.size())));
                    };
                    const size_t tail_off = probe_audio.size() - scfg.window_samples;
                    std::span<const float> tail_sp(probe_audio.data() + tail_off, scfg.window_samples);
                    const float tail_rms = calc_rms(tail_sp);
                    if (tail_rms >= scfg.min_window_rms) {
                        const float tail_cos = state.score_audio_against_wake_speaker_locked(
                            tail_sp, asr_wake_ref_emb, asr_wake_ref_name);
                        if (tail_cos >= -0.99f && tail_cos < scfg.leave_cos_thresh) {
                            const size_t head_n = std::min(probe_audio.size(), scfg.head_samples);
                            const float head_cos = state.score_audio_against_wake_speaker_locked(
                                std::span<const float>(probe_audio.data(), head_n), asr_wake_ref_emb, asr_wake_ref_name);
                            llama_voice::SpeakerLeaveTracker scan(scfg);
                            scan.set_head_cos(head_cos);
                            if (scan.head_confirmed()) {
                                for (size_t ws = scfg.step_samples * 3u; ws + scfg.window_samples <= probe_audio.size(); ws += scfg.step_samples) {
                                    std::span<const float> wsp(probe_audio.data() + ws, scfg.window_samples);
                                    const float wrms = calc_rms(wsp);
                                    if (wrms < scfg.min_window_rms) continue;
                                    const float wcos = state.score_audio_against_wake_speaker_locked(
                                        wsp, asr_wake_ref_emb, asr_wake_ref_name);
                                    if (scan.observe_window(ws, probe_audio.size(), wrms, wcos)) break;
                                }
                                if (scan.triggered() && scan.trim_end_sample() < asr_samples.size()) {
                                    const double old_s = static_cast<double>(asr_samples.size()) / 16000.0;
                                    const size_t cut   = std::min(scan.trim_end_sample(), asr_samples.size());
                                    asr_samples.resize(cut);
                                    if (!raw_asr_backup.empty() && raw_asr_backup.size() > cut) {
                                        raw_asr_backup.resize(cut);
                                    }
                                    asr_spk_leave_trimmed = true;
                                    res = state.transcribe_locked(asr_samples, 16000, 0, true, asr_req_lang);
                                    std::fprintf(stderr,
                                                 "[Wyoming ASR] Speaker-leave tail trim (%.2fs->%.2fs, head=%.2f, tail=%.2f) -> %s\n",
                                                 old_s, static_cast<double>(cut) / 16000.0, head_cos, tail_cos, res.text.c_str());
                                }
                            }
                        }
                    }
                }
            }
            // Symmetric adaptive filter rescue (--audio-filter-adaptive):
            // 1) Harsh noise (SNR < 5 dB, e.g. roaring range hood) with low confidence: re-denoise with 12 dB floor + AGC.
            // 2) Quiet/moderate far-field room (SNR >= 8 dB) where DPDFNet suppressed faint consonants (lp < -0.14):
            //    check raw audio (~45 ms) and adopt if Cohere is meaningfully more confident (+0.03 logprob).
            // 0 ms overhead on normal high-confidence turns (lp >= -0.14).
            const std::string recent_wmodel = asr_had_wake_preroll ? state.get_recent_wake_model(15.0) : std::string{};
            const bool low_conf_for_rescue = res.text.empty() || (!state.stt_is_whisper && res.avg_logprob < -0.14f);
            const bool one_breath_lost_wake = asr_had_wake_preroll && asr_has_cmd_cur &&
                raw_asr_backup.size() > 16000 &&
                !res.text.empty() &&
                !recent_wmodel.empty() &&
                llama_voice::strip_leading_wake_phrase(res.text, recent_wmodel, state.wake_custom_phrases) == res.text;
            if (!vad_no_speech && !raw_asr_backup.empty() &&
                (low_conf_for_rescue || one_breath_lost_wake)) {
                const float turn_snr = estimate_clip_snr_db(raw_asr_backup);
                // Trim dead leading/trailing wake-gap room noise/clicks from raw rescue audio while keeping
                // 320 ms pre-pad (and keeping start=0 on one-breath wake-loss rescue so quiet wake words stay intact).
                static const bool raw_rescue_vad_trim = []() {
                    const char * e = std::getenv("GGML_ARIFI_ASR_VAD_TRIM");
                    return !(e && std::strcmp(e, "0") == 0);
                }();
                std::vector<float> raw_for_rescue = raw_asr_backup;
                if (raw_rescue_vad_trim && state.has_vad() && raw_for_rescue.size() >= 19200) {
                    auto vst   = state.vad.make_state();
                    auto probs = state.vad.process_stream(raw_for_rescue, vst);
                    const auto tb = llama_voice::compute_vad_speech_trim_bounds(
                        probs, raw_for_rescue.size(), state.vad_threshold,
                        llama_voice::SileroVadModel::kWindowSamples,
                        /*min_clip_samples=*/19200, /*pre_pad_samples=*/5120,
                        /*post_pad_samples=*/8192, /*min_trim_samples=*/4000,
                        /*silence_floor=*/0.20f,
                        /*allow_trim_start=*/!one_breath_lost_wake);
                    if (tb.trimmed) {
                        raw_for_rescue.assign(
                            raw_asr_backup.begin() + static_cast<std::ptrdiff_t>(tb.start_sample),
                            raw_asr_backup.begin() + static_cast<std::ptrdiff_t>(tb.end_sample));
                    }
                }
                if (turn_snr < 5.0f && (res.text.empty() || res.avg_logprob < -0.50f)) {
                    auto clean12 = state.dpdfnet.denoise(raw_for_rescue, 16000, /*attn_limit_db=*/12.0f);
                    if (clean12.size() >= 4800) {
                        apply_stage2_agc(clean12);
                        auto r12 = state.transcribe_locked(clean12, 16000, 0, true, asr_req_lang);
                        if (!r12.text.empty() && (res.text.empty() || state.stt_is_whisper || r12.avg_logprob > res.avg_logprob + 0.05f)) {
                            std::fprintf(stderr, "[Wyoming ASR] Adaptive 12dB floor rescue (SNR=%.1fdB, lp=%.2f->%.2f): %s\n",
                                         turn_snr, res.avg_logprob, r12.avg_logprob, r12.text.c_str());
                            res = std::move(r12);
                            asr_samples = std::move(clean12);
                        }
                    }
                } else if (turn_snr >= 5.0f || one_breath_lost_wake) {
                    auto r_raw = state.transcribe_locked(raw_for_rescue, 16000, 0, true, asr_req_lang);
                    const bool res_has_wake = !recent_wmodel.empty() && !res.text.empty() &&
                        llama_voice::strip_leading_wake_phrase(res.text, recent_wmodel, state.wake_custom_phrases) != res.text;
                    const bool raw_has_wake = !recent_wmodel.empty() && !r_raw.text.empty() &&
                        llama_voice::strip_leading_wake_phrase(r_raw.text, recent_wmodel, state.wake_custom_phrases) != r_raw.text;
                    const bool raw_wins = !r_raw.text.empty() && (
                        res.text.empty() ||
                        (low_conf_for_rescue && r_raw.avg_logprob > res.avg_logprob + 0.03f) ||
                        (raw_has_wake && !res_has_wake && r_raw.avg_logprob >= res.avg_logprob - 0.12f));
                    if (raw_wins) {
                        std::fprintf(stderr, "[Wyoming ASR] Adaptive raw rescue (SNR=%.1fdB, lp=%.2f->%.2f, wake=%d->%d): %s\n",
                                     turn_snr, res.avg_logprob, r_raw.avg_logprob,
                                     res_has_wake ? 1 : 0, raw_has_wake ? 1 : 0, r_raw.text.c_str());
                        res = std::move(r_raw);
                        asr_samples = std::move(raw_for_rescue);
                    }
                }
            }
            // Wake-preroll forced-prefix continuation recovery (100% wake-phrase-agnostic, 0 extra VRAM):
            // When the prepended audio explicitly starts with a wake word (VAD-SPOTTER or active-tail
            // one-breath handoff) yet unconstrained decoding misheard the wake phrase ("You are the stern
            // of the kitchen." / "Driver's kitchen light on."), condition Cohere's decoder on the verified
            // wake prefix so cross-attention aligns the wake word cleanly and recovers the true opening
            // command word ("Turn on the kitchen." / "Kitchen light on."). Kill-switch: GGML_ARIFI_WAKE_PREFIX_DECODE=0.
            static const bool wake_prefix_decode_enabled = []() {
                const char * e = std::getenv("GGML_ARIFI_WAKE_PREFIX_DECODE");
                return !(e && std::strcmp(e, "0") == 0);
            }();
            if (wake_prefix_decode_enabled && !vad_no_speech && state.stt_is_cohere &&
                asr_had_wake_preroll && asr_preroll_includes_wake &&
                !recent_wmodel.empty() && !res.text.empty() && asr_rate == 16000 && asr_samples.size() >= 8000) {
                const bool exact_wake_missing =
                    llama_voice::strip_leading_wake_phrase(res.text, recent_wmodel, state.wake_custom_phrases, /*from_wake_preroll=*/false) == res.text;
                if (exact_wake_missing) {
                    const auto pr = state.try_wake_prefix_decode_locked(asr_samples, recent_wmodel, asr_req_lang);
                    if (pr.recovered && pr.cmd_text != res.text) {
                        const bool preroll_vocative_garble =
                            llama_voice::strip_leading_wake_phrase(res.text, recent_wmodel, state.wake_custom_phrases, /*from_wake_preroll=*/true) != res.text;
                        const bool accept_pr =
                            preroll_vocative_garble ||
                            (res.avg_logprob < -0.06f && pr.cmd_logprob >= -0.40f) ||
                            (pr.cmd_logprob >= res.avg_logprob - 0.18f && pr.cmd_logprob >= -0.35f);
                        if (accept_pr) {
                            std::fprintf(stderr,
                                         "[Wyoming ASR] Wake-prefix recovery (\"%s\" -> \"%s\" + \"%s\", margin=%.2f, lp=%.2f->%.2f, %.1f ms)\n",
                                         res.text.c_str(), pr.prefix_used.c_str(), pr.cmd_text.c_str(),
                                         pr.prefix_margin, res.avg_logprob, pr.cmd_logprob, pr.ms);
                            res.text        = pr.cmd_text;
                            res.avg_logprob = pr.cmd_logprob;
                        }
                    }
                }
            }
            // If VAD-SPOTTER already captured & verified a completed one-breath command ("Jarvis, turn on the kitchen.")
            // and the user spoke ZERO new speech after wake, adopt that verified command if re-decoding lost the wake phrase
            // AND did not already decode a longer complete command (never clobber "Turn off the kitchen." with "Turn off the")!
            if (!vad_no_speech && !pending_wake_handoff_text.empty() && !asr_post_preroll_speech) {
                auto count_words_simple = [](const std::string & s) -> int {
                    int n = 0;
                    bool in_w = false;
                    for (unsigned char c : s) {
                        if (std::isalnum(c)) {
                            if (!in_w) { ++n; in_w = true; }
                        } else {
                            in_w = false;
                        }
                    }
                    return n;
                };
                const bool still_lost_wake = res.text.empty() ||
                    (!recent_wmodel.empty() &&
                     llama_voice::strip_leading_wake_phrase(res.text, recent_wmodel, state.wake_custom_phrases) == res.text);
                const bool res_is_longer = count_words_simple(res.text) > count_words_simple(pending_wake_handoff_text);
                if (still_lost_wake && !res_is_longer) {
                    std::fprintf(stderr, "[Wyoming ASR] Adopted completed one-breath VAD-SPOTTER transcript (lp=%.2f): %s\n",
                                 pending_wake_handoff_lp, pending_wake_handoff_text.c_str());
                    res.text = pending_wake_handoff_text;
                    res.avg_logprob = pending_wake_handoff_lp;
                }
            }
            if (!vad_no_speech && eos_reason && std::strcmp(eos_reason, "server-vad:timeout") == 0 &&
                !state.stt_is_whisper && res.avg_logprob < -0.45f) {
                // 15 s timeout without EOS arming + low-confidence STT ("Thank you." on room noise) -> silence
                vad_no_speech = true;
            }
            transcript = vad_no_speech ? std::string{} : state.transcript_rules.normalize(res.text);
            // Lossless one-breath wake handoff cleanup: when a wake handoff pre-roll was prepended
            // (or a wake occurred within 4 s), strip any leading wake phrase ("Jarvis, turn on the kitchen."
            // -> "Turn on the kitchen.") so we can pass full one-breath audio without ever clipping opening words!
            if (!transcript.empty() && (asr_had_wake_preroll || !state.get_recent_wake_model(4.0).empty())) {
                const std::string wmodel = state.get_recent_wake_model(15.0);
                if (!wmodel.empty()) {
                    const std::string stripped = llama_voice::strip_leading_wake_phrase(
                        transcript, wmodel, state.wake_custom_phrases, asr_had_wake_preroll);
                    if (!stripped.empty() && stripped != transcript) {
                        transcript = stripped;
                    }
                }
            }
            float rms_dbfs = -96.0f;
            float snr_db = compute_audio_snr_db(asr_samples, rms_dbfs);

            std::string spk_note;
            std::string utt_spk_name;
            float       utt_spk_score = 0.0f;
            bool speaker_blocked = false;
            bool utt_owner_match = false;
            std::vector<float> utt_emb;
            if (!vad_no_speech && (state.has_enrolled_speakers() || state.wake_voxlock_active()) &&
                state.has_speaker_id() && !asr_samples.empty()) {
                llama_voice::SpeakerMatch sm;
                if (state.identify_utterance_speaker_locked(asr_samples, asr_rate, sm, &speaker_blocked, &utt_emb)) {
                    utt_owner_match = true;
                    utt_spk_name    = sm.name;
                    utt_spk_score   = sm.score;
                    char sbuf[128];
                    std::snprintf(sbuf, sizeof(sbuf), "spk=%s(%.2f)", sm.name.c_str(), sm.score);
                    spk_note = sbuf;
                } else if (speaker_blocked) {
                    char sbuf[128];
                    std::snprintf(sbuf, sizeof(sbuf), "spk=BLOCKED:%s(%.2f)", sm.name.c_str(), sm.score);
                    spk_note = sbuf;
                }
            }

            // Speaker-Locked VoxLock Multi-Person Isolation (L-074 + INC-050, 0 MiB VRAM, pure CPU AVX-512):
            // Suppresses overlapping guests / background TV / music dialogue by +9..15 dB while adding 0.0 ms
            // latency on crisp single-speaker turns in --wake-voxlock auto mode!
            // INC-050 fixes: uses the turn's audio-start speaker/VoxLock snapshot (never expires during long clips),
            // supports >15 s clips by isolating the opening 12 s command window on max-dur/overlap mixes, runs
            // post-trim Silero VAD on isolated audio to kill suppressed background tails, and lets isolated target
            // speech beat higher-logprob competing background speech.
            std::string voxlock_note;
            const bool eos_is_max_dur = (eos_reason && std::strcmp(eos_reason, "server-vad:max-dur") == 0);
            const bool has_turn_ref   = !asr_wake_ref_emb.empty() || !asr_wake_ref_name.empty();
            float mix_wake_cos        = -1.0f;
            if (has_turn_ref && !utt_emb.empty() && !asr_wake_ref_emb.empty()) {
                mix_wake_cos = llama_voice::SpeakerIdModel::cosine_similarity(utt_emb, asr_wake_ref_emb);
            } else if (has_turn_ref && !asr_samples.empty() && asr_rate == 16000 && !vad_no_speech) {
                const size_t probe_n = std::min<size_t>(asr_samples.size(), 16000u * 6u);
                mix_wake_cos = state.score_audio_against_wake_speaker_locked(
                    std::span<const float>(asr_samples.data(), probe_n), asr_wake_ref_emb, asr_wake_ref_name);
            }
            const bool same_verified_owner = utt_owner_match && !asr_wake_ref_name.empty() && (asr_wake_ref_name == utt_spk_name);
            const bool spk_mismatch = has_turn_ref && !same_verified_owner && mix_wake_cos >= -0.5f &&
                                      (mix_wake_cos < 0.30f || (mix_wake_cos < 0.38f && !state.stt_is_whisper && res.avg_logprob < -0.10f));

            if (!vad_no_speech && state.wake_voxlock_active() && asr_rate == 16000 && asr_vl_has_snap) {
                const bool low_conf = !state.stt_is_whisper && res.avg_logprob < -0.18f;
                const bool low_snr  = snr_db < 12.0f;
                const bool want_vl  = (state.wake_voxlock_mode == "always") ||
                                      asr_vl_head_rescued || eos_is_max_dur ||
                                      asr_spk_leave.unconfirmed_triggered() ||
                                      (asr_is_cont_followup && !utt_owner_match) ||
                                      transcript.empty() || low_conf || spk_mismatch || low_snr || speaker_blocked;
                if (want_vl) {
                    llama_voice::VoxLockStats vl_st{};
                    std::vector<float> vl_audio;
                    std::string vl_spk = asr_vl_spk_snap.empty() ? "wake_speaker" : asr_vl_spk_snap;
                    if (state.resolve_voxlock_enrollment(asr_vl_enr_snap, asr_vl_ref_snap, vl_spk)) {
                        std::vector<float> vl_mix;
                        if (!raw_asr_backup.empty()) {
                            vl_mix = raw_asr_backup;
                        } else if (!asr_pcm16.empty()) {
                            vl_mix.resize(asr_pcm16.size());
                            for (size_t i = 0; i < asr_pcm16.size(); ++i) {
                                vl_mix[i] = static_cast<float>(asr_pcm16[i]) / 32768.0f;
                            }
                        } else {
                            vl_mix = asr_samples;
                        }
                        // Never refuse long clips (>15 s): on max-dur / overlap, isolate the opening 12 s
                        // command window; otherwise cap cleanly at 20 s.
                        const size_t vl_max_samp = (eos_is_max_dur || spk_mismatch) ? (16000u * 12u) : (16000u * 20u);
                        if (vl_mix.size() > vl_max_samp) {
                            vl_mix.resize(vl_max_samp);
                        }
                        if (vl_mix.size() >= 4800) {
                            state.wake_voxlock_runs.fetch_add(1);
                            std::lock_guard<std::mutex> vlk(state.voxlock_mu);
                            vl_audio = state.voxlock.isolate(vl_mix, 16000, asr_vl_enr_snap, &vl_st);
                        }
                    }

                    // Run Silero VAD trim on the isolated target track to strip residual suppressed
                    // background audio (e.g. Quran/TV tail) and detect pure target-speaker silence!
                    bool vl_vad_no_speech = false;
                    if (vl_audio.size() >= 4800 && state.has_vad()) {
                        auto vst   = state.vad.make_state();
                        auto probs = state.vad.process_stream(vl_audio, vst);
                        const auto tb = llama_voice::compute_vad_speech_trim_bounds(
                            probs, vl_audio.size(), std::max(0.30f, state.vad_threshold - 0.05f),
                            llama_voice::SileroVadModel::kWindowSamples,
                            /*min_clip_samples=*/4800, /*pre_pad_samples=*/4800,
                            /*post_pad_samples=*/6400, /*min_trim_samples=*/3200,
                            /*silence_floor=*/0.22f, /*allow_trim_start=*/true);
                        if (tb.no_speech) {
                            vl_vad_no_speech = true;
                        } else if (tb.trimmed && tb.end_sample > tb.start_sample + 3200) {
                            std::vector<float> trimmed(
                                vl_audio.begin() + static_cast<std::ptrdiff_t>(tb.start_sample),
                                vl_audio.begin() + static_cast<std::ptrdiff_t>(tb.end_sample));
                            vl_audio = std::move(trimmed);
                        }
                    }

                    if (vl_vad_no_speech) {
                        if (asr_vl_head_rescued || spk_mismatch || asr_is_cont_followup || eos_is_max_dur) {
                            state.wake_voxlock_wins.fetch_add(1);
                            vad_no_speech = true;
                            transcript.clear();
                            voxlock_note = "voxlock=target-silent(" + vl_spk + ")";
                        }
                    } else if (vl_audio.size() >= 4800) {
                        auto vl_res = state.transcribe_locked(vl_audio, 16000, 0, true, asr_req_lang);
                        float vl_wake_cos = -1.0f;
                        bool vl_spk_blocked = false;
                        bool vl_owner_ok = false;
                        llama_voice::SpeakerMatch vl_sm;
                        std::vector<float> vl_emb;
                        if (state.has_speaker_id() && (state.has_enrolled_speakers() || has_turn_ref)) {
                            vl_owner_ok = state.identify_utterance_speaker_locked(vl_audio, 16000, vl_sm, &vl_spk_blocked, &vl_emb);
                            if (has_turn_ref && !vl_emb.empty() && !asr_wake_ref_emb.empty()) {
                                vl_wake_cos = llama_voice::SpeakerIdModel::cosine_similarity(vl_emb, asr_wake_ref_emb);
                            } else if (has_turn_ref) {
                                vl_wake_cos = state.score_audio_against_wake_speaker_locked(
                                    vl_audio, asr_wake_ref_emb, asr_wake_ref_name);
                            }
                        }
                        const bool strong_bio_win =
                            (vl_owner_ok && !same_verified_owner) ||
                            (mix_wake_cos >= -0.5f && vl_wake_cos >= std::max(0.28f, mix_wake_cos + 0.08f));
                        const bool biometric_win = strong_bio_win ||
                            (mix_wake_cos >= 0.0f && vl_wake_cos >= mix_wake_cos + 0.08f &&
                             (state.stt_is_whisper || vl_res.avg_logprob >= res.avg_logprob - 0.18f));
                        const bool conf_win      = !state.stt_is_whisper && (vl_res.avg_logprob > res.avg_logprob + 0.05f);
                        const bool unblock_win   = speaker_blocked && !vl_spk_blocked && !vl_res.text.empty();
                        const bool vl_wins       = !vl_res.text.empty() && (
                            (state.wake_voxlock_mode == "always") ||
                            res.text.empty() || unblock_win || biometric_win || conf_win);
                        if (vl_wins) {
                            state.wake_voxlock_wins.fetch_add(1);
                            char vbuf[180];
                            std::snprintf(vbuf, sizeof(vbuf), "voxlock=WIN(%s%s,cos %.2f->%.2f,lp %.2f->%.2f,%.0fms)",
                                          vl_spk.c_str(), asr_vl_head_rescued ? ":overlap" : "",
                                          mix_wake_cos, vl_wake_cos,
                                          res.avg_logprob, vl_res.avg_logprob, vl_st.total_ms);
                            voxlock_note = vbuf;
                            res         = std::move(vl_res);
                            asr_samples = std::move(vl_audio);
                            utt_emb     = std::move(vl_emb);
                            mix_wake_cos = vl_wake_cos;
                            snr_db      = compute_audio_snr_db(asr_samples, rms_dbfs);
                            transcript  = state.transcript_rules.normalize(res.text);
                            if (!transcript.empty() && (asr_had_wake_preroll || asr_has_direct_wake || !state.get_recent_wake_model(4.0).empty())) {
                                const std::string wmodel = state.get_recent_wake_model(60.0);
                                if (!wmodel.empty()) {
                                    const std::string stripped = llama_voice::strip_leading_wake_phrase(
                                        transcript, wmodel, state.wake_custom_phrases, asr_had_wake_preroll);
                                    if (!stripped.empty() && stripped != transcript) transcript = stripped;
                                }
                            }
                            speaker_blocked = vl_spk_blocked;
                            utt_owner_match = vl_owner_ok;
                            if (vl_owner_ok) {
                                utt_spk_name  = vl_sm.name;
                                utt_spk_score = vl_sm.score;
                                char sbuf[128];
                                std::snprintf(sbuf, sizeof(sbuf), "spk=%s(%.2f)", vl_sm.name.c_str(), vl_sm.score);
                                spk_note = sbuf;
                            } else if (!vl_spk_blocked) {
                                spk_note.clear();
                            }
                        } else {
                            char vbuf[140];
                            std::snprintf(vbuf, sizeof(vbuf), "voxlock=keep-orig(cos %.2f->%.2f,%.0fms)",
                                          mix_wake_cos, vl_wake_cos, vl_st.total_ms);
                            voxlock_note = vbuf;
                        }
                    }
                }
            }

            // Hard speaker-lock gate on HA cont=1 direct :10301 follow-up turns & 30s max-dur non-owner walls (INC-050):
            // Runs BEFORE Sidechat-GGUF so pure background recitation/TV on a no-wake follow-up can never get
            // scored as resp=0.997 against conversation history and sent to Tier 2.
            static const bool cont_speaker_gate_enabled = []() {
                const char * e = std::getenv("GGML_ARIFI_CONT_SPEAKER_GATE");
                return !(e && std::strcmp(e, "0") == 0);
            }();
            std::string gate_note = vad_no_speech ? "vad:no-speech" : "";
            if (cont_speaker_gate_enabled && !transcript.empty() && has_turn_ref && !utt_owner_match) {
                if (!asr_has_direct_wake && asr_is_cont_followup && mix_wake_cos >= -0.5f && mix_wake_cos < 0.28f) {
                    char gbuf[96];
                    std::snprintf(gbuf, sizeof(gbuf), "cont-followup:non-owner (cos=%.2f)", mix_wake_cos);
                    gate_note = gbuf;
                    transcript.clear();
                } else if (eos_is_max_dur && mix_wake_cos >= -0.5f && mix_wake_cos < 0.22f) {
                    char gbuf[96];
                    std::snprintf(gbuf, sizeof(gbuf), "max-dur:non-owner (cos=%.2f)", mix_wake_cos);
                    gate_note = gbuf;
                    transcript.clear();
                }
            }

            if (state.chatter_gate && !transcript.empty()) {
                llama_voice::ChatterGateContext gctx;
                float w_peak = 0.0f;
                bool  w_owner = false;
                if (state.get_recent_wake_state(15.0, w_peak, w_owner)) {
                    gctx.has_wake_context    = true;
                    gctx.wake_peak           = w_peak;
                    gctx.wake_verified_owner = w_owner || utt_owner_match;
                } else if (utt_owner_match) {
                    gctx.has_wake_context    = true;
                    gctx.wake_verified_owner = true;
                }
                gctx.speaker_blocked    = speaker_blocked;
                gctx.asr_has_confidence = !state.stt_is_whisper && !res.tokens.empty();
                gctx.asr_avg_logprob    = res.avg_logprob;
                gctx.audio_snr_db       = snr_db;
                gctx.in_followup_window = state.was_recent_followup_wake(15.0);
                gctx.speaker            = utt_owner_match ? utt_spk_name : "Speaker 1";
                gctx.history            = state.get_recent_turns(90.0);

                auto [kept, note] = state.chatter_gate->check(transcript, &state.transcript_rules, gctx);
                transcript = std::move(kept);
                gate_note  = std::move(note);
            } else if (speaker_blocked) {
                transcript.clear();
                gate_note = "self-voice blocked";
            }

            if (!transcript.empty() && utt_owner_match && state.speaker_tag_transcript && !spk_note.empty()) {
                const size_t eq = spk_note.find('=');
                const size_t lp = spk_note.find('(');
                if (eq != std::string::npos && lp != std::string::npos && lp > eq + 1) {
                    transcript = "[" + spk_note.substr(eq + 1, lp - eq - 1) + "] " + transcript;
                }
            }

            if (!transcript.empty()) {
                state.record_stt_context(transcript, utt_spk_name, utt_spk_score);
                state.record_user_turn(utt_owner_match ? utt_spk_name : "Speaker 1", transcript);
                if (utt_owner_match) {
                    state.record_conv_speaker_turn(utt_spk_name, utt_emb);
                    if (utt_spk_score >= 0.50f && snr_db >= 14.0f && asr_rate == 16000 && asr_samples.size() >= 24000u) {
                        state.maybe_cache_clean_voxlock_target(utt_spk_name, asr_samples);
                    }
                }
            }
            const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_asr0).count()
                                    + (used_smart_peek ? res.total_ms : 0.0);
            const double rtf = (res.total_ms / 1000.0) / (res.audio_s > 1e-6 ? res.audio_s : 1e-6);
            std::fprintf(stderr, "[Wyoming ASR] audio=%.2fs in %.1f ms (stt=%.1f ms RTF=%.4f lp=%.2f snr=%.1fdB, %s%.0f ms%s%s%s%s%s%s%s%s) -> %s\n",
                         res.audio_s, total_ms, res.total_ms, rtf, res.avg_logprob, snr_db,
                         (used_stream && used_filter) ? "dpdf+stream " : (used_stream ? "stream " : (used_filter ? "filter+" : "raw ")),
                         filter_ms,
                         (eos_reason && eos_reason[0]) ? ", eos=" : "",
                         (eos_reason && eos_reason[0]) ? eos_reason : "",
                         gate_note.empty() ? "" : ", ",
                         gate_note.c_str(),
                         spk_note.empty() ? "" : ", ",
                         spk_note.c_str(),
                         voxlock_note.empty() ? "" : ", ",
                         voxlock_note.c_str(),
                         transcript.c_str());
            {
                llama_voice::WakeAsrTurnRecord trec;
                trec.time        = ServerState::current_local_iso_time();
                trec.kind        = "asr";
                trec.model       = state.stt_is_cohere ? "cohere_asr_v2" : (state.stt_is_whisper ? "whisper" : "moonshine");
                trec.source      = "wyoming-asr";
                trec.accepted    = !transcript.empty();
                trec.reason      = gate_note;
                trec.speaker     = utt_spk_name;
                trec.speaker_cos = utt_spk_score;
                trec.handoff_ms  = asr_handoff_ms_cur;
                trec.has_cmd     = asr_has_cmd_cur;
                trec.audio_s     = res.audio_s;
                trec.stt_ms      = res.total_ms;
                trec.total_ms    = total_ms;
                trec.eos_reason  = (eos_reason && eos_reason[0]) ? eos_reason : "";
                trec.avg_logprob = res.avg_logprob;
                trec.snr_db      = snr_db;
                trec.voxlock     = voxlock_note;
                trec.transcript  = transcript;
                state.wake_asr_log.record(std::move(trec));
            }
        } else {
            release_asr_filter();
            if (eos_reason && eos_reason[0]) {
                llama_voice::WakeAsrTurnRecord trec;
                trec.time       = ServerState::current_local_iso_time();
                trec.kind       = "asr";
                trec.model      = state.stt_is_cohere ? "cohere_asr_v2" : (state.stt_is_whisper ? "whisper" : "moonshine");
                trec.source     = "wyoming-asr";
                trec.accepted   = false;
                trec.reason     = "no-audio";
                trec.handoff_ms = asr_handoff_ms_cur;
                trec.has_cmd    = asr_has_cmd_cur;
                trec.eos_reason = eos_reason;
                state.wake_asr_log.record(std::move(trec));
            }
        }
        const std::string tjson = "{\"text\":\"" + json_escape(transcript) + "\"}";
        const bool ok = wyoming_write_event(fd, "transcript", tjson);
        asr_samples.clear();
        asr_clean_samples.clear();
        asr_pcm16.clear();
        return ok;
    };

    auto write_raw_pcm = [&](const int16_t * data, size_t n_samples) -> bool {
        if (!data || n_samples == 0) return true;
        state.tap_playback_ref_pcm16(std::span<const int16_t>(data, n_samples), rate);
        char audio_hdr[96];
        std::snprintf(audio_hdr, sizeof(audio_hdr), "{\"rate\":%u,\"width\":2,\"channels\":1}", rate);
        if (!audio_started) {
            if (!wyoming_write_event(fd, "audio-start", audio_hdr)) return false;
            audio_started = true;
        }
        const uint8_t * raw = reinterpret_cast<const uint8_t *>(data);
        const size_t total  = n_samples * sizeof(int16_t);
        for (size_t off = 0; off < total; off += chunk_b) {
            const size_t n = std::min(chunk_b, total - off);
            if (!wyoming_write_event(fd, "audio-chunk", audio_hdr, raw + off, n)) return false;
        }
        return true;
    };

    auto send_pcm = [&](const std::vector<int16_t> & pcm, bool is_new_clause = true) -> bool {
        if (pcm.empty()) return true;
        if (is_new_clause && !wyo_tail_hold.empty()) {
            // Equal-power cosine crossfade (40 ms) directly from previous clause's room ambiance
            // into the opening breath of the new clause (eliminating dead digital-zero splices).
            const size_t xf_n = std::min({wyo_xfade_n, wyo_tail_hold.size(), pcm.size()});
            const size_t base = wyo_tail_hold.size() - xf_n;
            const float half_pi = 1.5707963267948966f;
            for (size_t i = 0; i < xf_n; ++i) {
                const float t     = (static_cast<float>(i) + 0.5f) / static_cast<float>(xf_n);
                const float w_out = std::cos(t * half_pi);
                const float w_in  = std::sin(t * half_pi);
                const float mix   = static_cast<float>(wyo_tail_hold[base + i]) * w_out +
                                    static_cast<float>(pcm[i]) * w_in;
                wyo_tail_hold[base + i] = static_cast<int16_t>(std::clamp(std::lround(mix), -32768l, 32767l));
            }
            if (pcm.size() > xf_n) {
                wyo_tail_hold.insert(wyo_tail_hold.end(), pcm.begin() + static_cast<std::ptrdiff_t>(xf_n), pcm.end());
            }
        } else {
            wyo_tail_hold.insert(wyo_tail_hold.end(), pcm.begin(), pcm.end());
        }
        if (wyo_tail_hold.size() > wyo_tail_hold_n) {
            const size_t n_emit = wyo_tail_hold.size() - wyo_tail_hold_n;
            if (!write_raw_pcm(wyo_tail_hold.data(), n_emit)) return false;
            wyo_tail_hold.erase(wyo_tail_hold.begin(), wyo_tail_hold.begin() + static_cast<std::ptrdiff_t>(n_emit));
        }
        return true;
    };

    auto flush_wyo_tail = [&]() -> bool {
        if (wyo_tail_hold.empty()) return true;
        std::vector<float> tail_f32(wyo_tail_hold.size());
        for (size_t i = 0; i < wyo_tail_hold.size(); ++i) {
            tail_f32[i] = static_cast<float>(wyo_tail_hold[i]) / 32768.0f;
        }
        llama_voice::dsp::StudioFxChain::apply_smooth_tail_fade(
            tail_f32, static_cast<float>(rate), 0.0f, 120.0f, 200.0f);
        std::vector<int16_t> faded;
        llama_voice::dsp::StudioFxChain::float_to_pcm16(tail_f32, faded);
        wyo_tail_hold.clear();
        return write_raw_pcm(faded.data(), faded.size());
    };

    auto stream_causal_clause = [&](const std::string & text, int engine_id) -> bool {
        bool first_chunk = true;
        bool write_ok = true;
        double audio_s = 0.0;
        const char * env_br = std::getenv("GGML_ARIFI_BREEZE_RESTORE");
        const bool breeze_restore_forced_off = (env_br && env_br[0] == '0');
        const bool breeze_restore_forced_on  = (env_br && env_br[0] == '1');
        const bool want_narrator_master = !breeze_restore_forced_off && (engine_id == 1) &&
            llama_voice::BreezeActorRouter::uses_narrator_mastering(voice_name);
        const bool breeze_neural_48k = (engine_id == 1 && rate == 48000u &&
            (breeze_restore_forced_on || want_narrator_master) && state.is_tts_restore_active());
        auto on_chunk = [&](std::span<const float> chunk_f32, bool /*is_final*/) -> bool {
            if (chunk_f32.empty()) return true;
            std::vector<int16_t> pcm;
            if (rate != 24000u && !breeze_neural_48k) {
                std::vector<float> tmp(chunk_f32.begin(), chunk_f32.end());
                auto up = llama_voice::dsp::resample_sinc(tmp, 24000u, rate);
                llama_voice::dsp::StudioFxChain::float_to_pcm16(up, pcm);
            } else {
                llama_voice::dsp::StudioFxChain::float_to_pcm16(chunk_f32, pcm);
            }
            audio_s += static_cast<double>(pcm.size()) / static_cast<double>(rate);
            const bool gap = first_chunk;
            first_chunk = false;
            if (!send_pcm(pcm, gap)) {
                write_ok = false;
                return false;
            }
            return true;
        };
        const auto parsed_dir = llama_voice::VoiceDirectives::parse_segments(
            text, wyo_active_mood, wyo_active_expr, wyo_active_lang, wyo_active_instruct);
        wyo_active_mood     = parsed_dir.final_mood;
        wyo_active_expr     = parsed_dir.final_expressiveness;
        wyo_active_instruct = parsed_dir.final_instruct;
        if (!parsed_dir.final_language.empty()) wyo_active_lang = parsed_dir.final_language;
        if (engine_id == 1) {
            llama_voice::BreezeTtsSynthOptions bopts;
            bopts.speaker   = voice_name.empty() ? "S0" : voice_name;
            bopts.instruct  = wyo_active_instruct;
            if (bopts.instruct.empty() && !wyo_active_mood.empty()) {
                bopts.instruct = llama_voice::BreezeActorRouter::mood_to_breeze_instruct(wyo_active_mood, voice_name);
            }
            bopts.studio_fx = false;
            bopts.seed      = static_cast<uint32_t>(wyo_reply_seed);
            // Clause 1 builds an underrun-proof runway (-1 -> 18/24 frames); follow-on clauses while
            // audio is already playing emit their first chunk fast (5 frames, ~550 ms) so the
            // playback buffer from the previous clause never drains between sentences.
            const int breeze_first_cf = audio_started ? 6 : -1;
            auto bres = state.synthesize_breeze_tts_stream_locked(
                text, bopts, on_chunk, breeze_first_cf, 16, 25, /*restore_48k=*/breeze_neural_48k);
            const double rtf = (bres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            std::fprintf(stderr, "[Wyoming TTS breeze-tts-2 stream] voice=%s mode=%s cfg=%dB sr=%u chars=%zu ttfa=%.1f ms audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         voice_name.c_str(), bres.mode.c_str(), bres.cfg_branches, rate, text.size(), bres.ttfa_ms, audio_s, bres.total_ms, rtf);
        } else {
            llama_voice::Qwen3TtsSynthOptions qopts;
            qopts.speaker   = voice_name.empty() ? "ryan" : voice_name;
            qopts.language  = wyo_active_lang.empty() ? "auto" : wyo_active_lang;
            qopts.instruct  = wyo_active_instruct;
            qopts.studio_fx = state.default_reverb_opts.studio_fx;
            const int qwen_first_cf = audio_started ? 6 : 12;
            auto qres = state.synthesize_qwen3_tts_stream_locked(text, qopts, on_chunk, qwen_first_cf, 10);
            const double rtf = (qres.total_ms / 1000.0) / (audio_s > 1e-6 ? audio_s : 1e-6);
            std::fprintf(stderr, "[Wyoming TTS qwen3-tts-12hz stream] voice=%s lang=%s chars=%zu ttfa=%.1f ms audio=%.2fs in %.1f ms (RTF=%.4f)\n",
                         qres.speaker.c_str(), qres.language.c_str(), text.size(), qres.ttfa_ms, audio_s, qres.total_ms, rtf);
        }
        return write_ok;
    };

    auto causal_stream_engine_for = [&](const std::string & text) -> int {
        const bool force_kale = ((role_mask & kWyoKale) != 0) && ((role_mask & kWyoReverb) == 0);
        if (force_kale || !state.has_tts() || !has_speech_chars(text)) return 0;
        if (state.use_breeze_tts_for(voice_name, "", text, "", wyo_active_lang) ||
            (wyo_reply_breeze && state.has_breeze_tts() && llama_voice::BreezeActorRouter::is_breeze_supported_lang(wyo_active_lang))) {
            wyo_reply_breeze = true;
            return 1;
        }
        if (state.use_qwen3_tts_for(voice_name, "", text, "", wyo_active_lang)) return 2;
        return 0;
    };

    auto synth_clause_pcm = [&](size_t ci, const std::string & text) -> PipelinedClauseAudio {
        PipelinedClauseAudio item;
        item.index = ci;
        if (!state.has_tts() || !has_speech_chars(text)) return item;
        const bool force_kale = ((role_mask & kWyoKale) != 0) && ((role_mask & kWyoReverb) == 0);
        char lbuf[256];
        if (!force_kale && state.use_kokoro_for(voice_name)) {
            llama_voice::KokoroSynthOptions kopts;
            kopts.voice     = voice_name.empty() ? "af_heart" : voice_name;
            kopts.studio_fx = state.default_reverb_opts.studio_fx;
            auto kres = state.synthesize_kokoro_locked(text, kopts);
            if (kres.sample_rate != rate && !kres.audio.empty()) {
                auto up = llama_voice::dsp::resample_sinc(kres.audio, kres.sample_rate, rate);
                llama_voice::dsp::StudioFxChain::float_to_pcm16(up, item.pcm);
            } else {
                llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
            }
            item.synth_ms = kres.total_ms;
            item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
            const double rtf = (kres.total_ms / 1000.0) / (item.audio_s > 1e-6 ? item.audio_s : 1e-6);
            std::snprintf(lbuf, sizeof(lbuf), "[Wyoming TTS kokoro-82m] voice=%s chars=%zu audio=%.2fs in %.1f ms (RTF=%.4f)",
                          kopts.voice.c_str(), text.size(), item.audio_s, kres.total_ms, rtf);
            item.log_line = lbuf;
            return item;
        }
        if (force_kale || state.use_kale_for(voice_name)) {
            llama_voice::KaleSynthOptions kopts;
            kopts.voice     = voice_name.empty() ? "kenzie" : voice_name;
            kopts.speed     = 1.16f;
            kopts.studio_fx = state.default_reverb_opts.studio_fx;
            auto kres = state.synthesize_kale_locked(text, kopts);
            if (kres.sample_rate != rate && !kres.audio.empty()) {
                auto up = llama_voice::dsp::resample_sinc(kres.audio, kres.sample_rate, rate);
                llama_voice::dsp::StudioFxChain::float_to_pcm16(up, item.pcm);
            } else {
                llama_voice::dsp::StudioFxChain::float_to_pcm16(kres.audio, item.pcm);
            }
            item.synth_ms = kres.total_ms;
            item.audio_s  = static_cast<double>(kres.audio.size()) / kres.sample_rate;
            const double rtf = (kres.total_ms / 1000.0) / (item.audio_s > 1e-6 ? item.audio_s : 1e-6);
            std::snprintf(lbuf, sizeof(lbuf), "[Wyoming TTS kale-nano] voice=%s chars=%zu audio=%.2fs in %.1f ms (RTF=%.4f)",
                          kopts.voice.c_str(), text.size(), item.audio_s, kres.total_ms, rtf);
            item.log_line = lbuf;
            return item;
        }
        // For Clause 1 before audio has started on live Wyoming, use 12-step OmniVoice so first-audio
        // stays sub-second (~900 ms) while Clause 2..N (pipelined during playback) run full 16-step studio!
        llama_voice::SynthesisOptions wyo_c1_opts;
        const llama_voice::SynthesisOptions * wyo_override = nullptr;
        if (!audio_started && ci == 0 && !llama_voice::BreezeActorRouter::is_fast_preset(voice_name)) {
            VoiceEntry ve;
            if (state.try_resolve_voice(voice_name, ve) && ve.defaults.sampler.steps > 12) {
                wyo_c1_opts = ve.defaults;
                wyo_c1_opts.sampler.steps = 12;
                wyo_override = &wyo_c1_opts;
            }
        }
        auto res = state.synthesize_locked(
            text, voice_name, wyo_override,
            &wyo_active_mood, &wyo_active_mood,
            &wyo_active_expr, &wyo_active_expr,
            &wyo_active_lang, &wyo_active_lang,
            /*skip_final_tail_fade=*/true,
            /*forced_seed=*/wyo_reply_seed,
            /*keep_48k=*/wyo_48k);
        if (res.sample_rate != rate && !res.audio_f32.empty()) {
            auto up = llama_voice::dsp::resample_sinc(res.audio_f32, res.sample_rate, rate);
            llama_voice::dsp::StudioFxChain::float_to_pcm16(up, item.pcm);
        } else {
            item.pcm = std::move(res.audio_pcm16);
        }
        item.synth_ms = res.total_ms;
        item.audio_s  = static_cast<double>(res.audio_f32.size()) / res.sample_rate;
        const double rtf = (res.total_ms / 1000.0) / (item.audio_s > 1e-6 ? item.audio_s : 1e-6);
        std::snprintf(lbuf, sizeof(lbuf), "[Wyoming TTS reverb-tts] voice=%s%s%s%s%s%s%s chars=%zu audio=%.2fs in %.1f ms (RTF=%.4f)",
                      voice_name.c_str(),
                      wyo_active_mood.empty() ? "" : " mood=",
                      wyo_active_mood.c_str(),
                      wyo_active_expr.empty() ? "" : " expr=",
                      wyo_active_expr.c_str(),
                      wyo_active_lang.empty() ? "" : " lang=",
                      wyo_active_lang.c_str(),
                      text.size(), item.audio_s, res.total_ms, rtf);
        item.log_line = lbuf;
        return item;
    };

    auto speak_clause = [&](const std::string & text) -> bool {
        if (const int ceng = causal_stream_engine_for(text); ceng > 0) {
            return stream_causal_clause(text, ceng);
        }
        // Route all clauses (including leading cues) through synthesize_locked -> synthesize_segments_locked
        // so live Wyoming playback always gets the exact same StudioFX-matched, equal-power crossfade join
        // as HTTP previews (no hard digital-zero PCM splices or underrun stalls).
        auto item = synth_clause_pcm(0, text);
        if (!item.log_line.empty()) std::fprintf(stderr, "%s\n", item.log_line.c_str());
        return send_pcm(item.pcm);
    };

    auto speak_clauses_pipelined = [&](const std::vector<std::string> & clauses) -> bool {
        bool any_causal = false;
        for (const auto & cl : clauses) {
            if (causal_stream_engine_for(cl) > 0) { any_causal = true; break; }
        }
        if (any_causal) {
            for (const auto & cl : clauses) {
                if (!speak_clause(cl)) return false;
            }
            return true;
        }
        return run_pipelined_clauses(
            clauses,
            synth_clause_pcm,
            [&](const PipelinedClauseAudio & item) -> bool {
                return send_pcm(item.pcm);
            });
    };

    WyomingEvent ev;
    while (!g_stop.load() && wyoming_read_event(fd, ev)) {
        if (ev.type == "describe") {
            const std::string info = build_wyoming_info_json(state, role_mask);
            if (!wyoming_write_event(fd, "info", info)) break;
        } else if (ev.type == "transcribe") {
            release_asr_filter();
            wake_active = false;
            asr_active  = true;
            asr_samples.clear();
            asr_pcm16.clear();
            asr_req_lang.clear();
            std::string req_l;
            if (json_get_string(ev.data_json, "language", req_l) && !req_l.empty()) {
                const std::string low_l = llama_voice::VoiceDirectives::to_lower_ascii(llama_voice::VoiceDirectives::trim(req_l));
                // If server runs --stt-lang auto, let HA's default "en" fall through to "auto",
                // while still honoring explicit non-English pipeline languages (e.g. "ro", "ar", "fr").
                const bool is_default_en = (low_l == "en" || low_l.rfind("en-", 0) == 0 || low_l.rfind("en_", 0) == 0);
                if (!(state.stt_lang == "auto" && is_default_en)) {
                    asr_req_lang = low_l;
                }
            }
        } else if (ev.type == "detect") {
            release_asr_filter();
            asr_active    = false;
            wake_active          = true;
            wake_detected        = false;
            wake_handoff_capture = false;
            wake_sess.reset();
            wake_batch_pcm.clear();
            if (state.has_wake()) {
                std::vector<std::string> req_names;
                (void) json_get_string_array(ev.data_json, "names", req_names);
                if (req_names.empty()) {
                    for (const auto & wm : state.wake.models()) req_names.push_back(wm.name);
                }
                wake_primary_name = !req_names.empty() ? req_names.front() : std::string("followup");
                wake_sess = std::make_unique<llama_voice::WakeWordSession>(state.wake, std::move(req_names), state.wake_cfg);
                vs_prev_dpdf_total = 0;
                vs_vad_state.reset();
                vs_vad_raw_state.reset();
                reset_vad_spotter(true);
            }
        } else if (ev.type == "audio-start" && wake_active) {
            double v = 0.0;
            wake_rate     = json_get_number(ev.data_json, "rate", v) ? static_cast<uint32_t>(v) : 16000;
            wake_width    = json_get_number(ev.data_json, "width", v) ? static_cast<uint32_t>(v) : 2;
            wake_ch       = json_get_number(ev.data_json, "channels", v) ? static_cast<uint32_t>(v) : 1;
            wake_detected        = false;
            wake_handoff_capture = false;
            if (wake_sess) wake_sess->reset();
            wake_batch_pcm.clear();
            vs_prev_dpdf_total   = 0;
            vs_cooldown_until_ms = 0;
            vs_bg_rms_ema        = 0.0f;
            vs_vad_state.reset();
            vs_vad_raw_state.reset();
            reset_vad_spotter(true);
        } else if (ev.type == "audio-chunk" && wake_active) {
            if (wake_sess && wake_width == 2 && wake_ch >= 1 && !ev.payload.empty()) {
                const size_t frames = ev.payload.size() / (2u * wake_ch);
                const int16_t * p16 = reinterpret_cast<const int16_t *>(ev.payload.data());
                std::vector<int16_t> mono;
                if (state.beamform_enabled && wake_ch >= 2 && wake_ch <= 8) {
                    if (!wyo_wake_bf || wyo_wake_bf->config().channels != static_cast<int>(wake_ch) ||
                        wyo_wake_bf->config().sample_rate != static_cast<int>(wake_rate)) {
                        auto bcfg = state.beamform_cfg;
                        bcfg.channels    = static_cast<int>(wake_ch);
                        bcfg.sample_rate = static_cast<int>(wake_rate);
                        wyo_wake_bf = std::make_unique<llama_voice::dsp::MultiMicBeamformer>(bcfg);
                    }
                    mono = wyo_wake_bf->process_interleaved_pcm16(std::span<const int16_t>(p16, frames * wake_ch));
                } else {
                    mono.resize(frames);
                    for (size_t i = 0; i < frames; ++i) {
                        int32_t acc = 0;
                        for (uint32_t c = 0; c < wake_ch; ++c) acc += p16[i * wake_ch + c];
                        mono[i] = static_cast<int16_t>(acc / static_cast<int32_t>(wake_ch));
                    }
                }
                if (mono.empty()) continue;
                std::vector<int16_t> pcm16k;
                std::span<const int16_t> feed_span = mono;
                if (wake_rate != 16000 && wake_rate > 0 && !mono.empty()) {
                    const size_t out_n = std::max<size_t>(1, static_cast<size_t>((static_cast<uint64_t>(mono.size()) * 16000ULL) / wake_rate));
                    pcm16k.resize(out_n);
                    for (size_t i = 0; i < out_n; ++i) {
                        const double src_pos = (static_cast<double>(i) * static_cast<double>(wake_rate)) / 16000.0;
                        const size_t idx0 = std::min(mono.size() - 1, static_cast<size_t>(src_pos));
                        const size_t idx1 = std::min(mono.size() - 1, idx0 + 1);
                        const double frac = src_pos - static_cast<double>(idx0);
                        pcm16k[i] = static_cast<int16_t>(std::lround(mono[idx0] * (1.0 - frac) + mono[idx1] * frac));
                    }
                    feed_span = pcm16k;
                }
                std::vector<int16_t> aec_wake_pcm;
                if (wyo_wake_aec && state.playback_ref_ring.is_playing(ServerState::now_ms())) {
                    std::vector<float> ref_f;
                    state.playback_ref_ring.read_reference(wyo_wake_aec_cursor, feed_span.size(), ServerState::now_ms(), ref_f);
                    std::vector<int16_t> ref_pcm(ref_f.size());
                    for (size_t i = 0; i < ref_f.size(); ++i) {
                        ref_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(ref_f[i] * 32767.0f, -32768.0f, 32767.0f)));
                    }
                    aec_wake_pcm = wyo_wake_aec->process_pcm16(feed_span, ref_pcm);
                    if (!aec_wake_pcm.empty()) {
                        feed_span = aec_wake_pcm;
                        state.update_live_aec_stats(wyo_wake_aec->stats());
                    }
                }
                std::vector<int16_t> derev_wake_pcm;
                if (wyo_wake_dereverb && !feed_span.empty()) {
                    derev_wake_pcm = wyo_wake_dereverb->process_pcm16(feed_span);
                    if (derev_wake_pcm.empty()) continue;
                    feed_span = derev_wake_pcm;
                }
                if (wake_handoff_capture && (state.wake_preroll_ms > 0 || state.wake_followup_s > 0.0f)) {
                    state.append_wake_handoff_pcm16(feed_span);
                }
                // Batch tiny Wyoming audio chunks (e.g. 20-32 ms) into openWakeWord's native 80 ms (1280-sample)
                // hop so DPDFNet runs full CHUNK=8 Pack16+VNNI512 batches and FeaturePipe avoids 4x memmove overhead!
                wake_batch_pcm.insert(wake_batch_pcm.end(), feed_span.begin(), feed_span.end());
                if (wake_batch_pcm.size() < 1280) {
                    continue;
                }
                const size_t run_n = (wake_batch_pcm.size() / 1280) * 1280;
                const bool playback_on = state.is_playback_active();
                const float floor_v = state.read_wake_dynamic_floor();
                const auto hits = wake_sess->process(std::span<const int16_t>(wake_batch_pcm.data(), run_n), floor_v);
                wake_batch_pcm.erase(wake_batch_pcm.begin(), wake_batch_pcm.begin() + static_cast<std::ptrdiff_t>(run_n));
                bool write_ok = true;
                bool chunk_detected = false;
                for (const auto & h : hits) {
                    if (h.is_nearmiss && !state.wake_verify) {
                        continue; // Never fire unverified soft-ear near-misses
                    }
                    auto recent_pcm       = wake_sess->recent_audio_16k(40000); // last 2.5 s @ 16 kHz
                    auto recent_clean_f32 = (wake_sess->has_dpdfnet_branch() && state.wake_cfg.dpdfnet_blend >= 0.70f)
                        ? wake_sess->recent_dpdfnet_audio_16k(40000)
                        : std::vector<float>{};
                    const std::string wake_src = std::string(h.from_dpdfnet ? "dpdfnet" : (h.from_filtered ? "room_filter" : "raw")) +
                                                 (h.is_nearmiss ? "+nearmiss" : "");
                    WakeVerifyResult ver;
                    if (state.wake_verify) {
                        if (h.is_nearmiss) state.wake_nearmiss_checked.fetch_add(1);
                        ver = state.verify_wake_stage2(h, recent_pcm, playback_on, recent_clean_f32);
                        if (!ver.accepted) {
                            if (!h.is_nearmiss) {
                                state.log_wake_detection(h, recent_pcm, &ver);
                                wake_sess->clear_refractory(h.model);
                                llama_voice::WakeAsrTurnRecord trec;
                                trec.time        = ServerState::current_local_iso_time();
                                trec.kind        = "wake";
                                trec.model       = h.model;
                                trec.source      = wake_src;
                                trec.accepted    = false;
                                trec.reason      = ver.reason;
                                trec.peak        = h.probability;
                                trec.speaker     = ver.speaker;
                                trec.speaker_cos = ver.speaker_cos;
                                trec.wake_stt    = ver.stt_text;
                                trec.avg_logprob = ver.stt_logprob;
                                trec.total_ms    = ver.ms;
                                state.wake_asr_log.record(std::move(trec));
                            }
                            std::fprintf(stderr,
                                         "[Wyoming Wake] %s %s prob=%.3f (src=%s, floor=%.2f, pb=%d, reason=%s, spk=%s:%.2f, self=%.2f, lp=%.2f, stt=%s, %.1f ms)\n",
                                         h.is_nearmiss ? "NEARMISS-DROP" : "REJECTED",
                                         h.model.c_str(), h.probability, wake_src.c_str(),
                                         floor_v, playback_on ? 1 : 0, ver.reason.c_str(),
                                         ver.speaker.c_str(), ver.speaker_cos, ver.self_cos,
                                         ver.stt_logprob,
                                         ver.stt_text.empty() ? "-" : ver.stt_text.c_str(), ver.ms);
                            continue;
                        }
                        if (h.is_nearmiss) {
                            state.wake_nearmiss_rescued.fetch_add(1);
                            wake_sess->mark_triggered(h.model);
                        }
                        state.log_wake_detection(h, recent_pcm, &ver);
                        state.record_wake_state(h.probability, ver.verified_owner, ver.speaker, ver.speaker_cos, h.model, wake_src, ver.speaker_emb);
                        state.record_wake_voxlock_ref(ver.verified_owner ? ver.speaker : "unknown", recent_pcm, recent_clean_f32);
                    } else {
                        state.log_wake_detection(h, recent_pcm, nullptr);
                        state.record_wake_state(h.probability, false, "unknown", 0.0f, h.model, wake_src);
                        state.record_wake_voxlock_ref("unknown", recent_pcm, recent_clean_f32);
                    }
                    wake_detected  = true;
                    chunk_detected = true;
                    int wake_handoff_ms_log = 0;
                    bool wake_has_cmd_log   = false;
                    if (state.wake_preroll_ms > 0) {
                        // Lossless one-breath handoff: if Stage-2 STT already heard command words after
                        // the wake phrase ("Jarvis, turn on the..."), preserve the full utterance from
                        // speech onset and let Wyoming ASR strip the leading wake phrase cleanly.
                        // On weak/nearmiss wakes without post-wake text, add extra margin past settle_delay_ms
                        // so Stage-2 latency never chops "turn on" / "turn off".
                        const bool weak_or_nm = h.is_nearmiss || (h.probability < state.wake_strong_thresh);
                        bool handoff_inc_wake = false;
                        auto handoff_pcm = llama_voice::extract_one_breath_wake_handoff(
                            recent_pcm, ver.stt_text, h.model, h.settle_delay_ms,
                            state.wake_preroll_ms, /*is_vad_spotter=*/false, weak_or_nm,
                            state.wake_custom_phrases, &handoff_inc_wake);
                        wake_handoff_ms_log = static_cast<int>(handoff_pcm.size() / 16u);
                        const std::string post_cmd = llama_voice::strip_leading_wake_phrase(ver.stt_text, h.model, state.wake_custom_phrases, /*from_wake_preroll=*/true);
                        wake_has_cmd_log    = !ver.stt_text.empty() && !post_cmd.empty() && post_cmd != ver.stt_text;
                        state.begin_wake_handoff_capture(handoff_pcm, wake_has_cmd_log, handoff_inc_wake);
                        wake_handoff_capture = true;
                    }
                    {
                        llama_voice::WakeAsrTurnRecord trec;
                        trec.time          = ServerState::current_local_iso_time();
                        trec.kind          = "wake";
                        trec.model         = h.model;
                        trec.source        = wake_src;
                        trec.accepted      = true;
                        trec.reason        = state.wake_verify ? ver.reason : "unverified";
                        trec.peak          = h.probability;
                        trec.speaker       = state.wake_verify ? ver.speaker : "unknown";
                        trec.speaker_cos   = state.wake_verify ? ver.speaker_cos : 0.0f;
                        trec.wake_stt      = ver.stt_text;
                        trec.handoff_ms    = wake_handoff_ms_log;
                        trec.has_cmd       = wake_has_cmd_log;
                        trec.avg_logprob   = ver.stt_logprob;
                        trec.total_ms      = ver.ms;
                        trec.custom_phrase = !state.wake_custom_phrases.empty() &&
                                             ver.reason.find("custom") != std::string::npos;
                        state.wake_asr_log.record(std::move(trec));
                    }
                    char djson[256];
                    std::snprintf(djson, sizeof(djson), "{\"name\":\"%s\",\"timestamp\":%lld}",
                                  json_escape(h.model).c_str(), static_cast<long long>(h.timestamp_ms));
                    if (state.wake_verify) {
                        std::fprintf(stderr,
                                     "[Wyoming Wake] DETECTED %s prob=%.3f (src=%s, floor=%.2f, pb=%d, stage2=%s, spk=%s:%.2f, self=%.2f, settle=%lldms, %.1f ms, ts=%lld ms)\n",
                                     h.model.c_str(), h.probability, wake_src.c_str(),
                                     floor_v, playback_on ? 1 : 0, ver.reason.c_str(),
                                     ver.speaker.c_str(), ver.speaker_cos, ver.self_cos,
                                     static_cast<long long>(h.settle_delay_ms), ver.ms,
                                     static_cast<long long>(h.timestamp_ms));
                    } else {
                        std::fprintf(stderr, "[Wyoming Wake] DETECTED %s prob=%.3f (src=%s, floor=%.2f, settle=%lldms, ts=%lld ms)\n",
                                     h.model.c_str(), h.probability, wake_src.c_str(),
                                     floor_v, static_cast<long long>(h.settle_delay_ms),
                                     static_cast<long long>(h.timestamp_ms));
                    }
                    state.trigger_wake_prewarm();
                    if (!wyoming_write_event(fd, "detection", djson)) {
                        write_ok = false;
                        break;
                    }
                }
                if (!write_ok) break;

                // Smart Zero-Wake Follow-Up Mode (post-TTS conversational window):
                // Only runs when --wake-followup-s > 0, Silero VAD is loaded, Jarvis finished speaking,
                // and no normal wake already triggered. Pre-screens via Multi-Turn Sidechat so genuine
                // follow-ups trigger seamlessly (with zero clipped words) while TV/side chatter is ignored!
                const int64_t fu_now = ServerState::now_ms();
                if (hits.empty() && state.wake_followup_s > 0.0f && state.has_vad() &&
                    state.is_followup_window_active(fu_now, playback_on) && fu_now >= fu_cooldown_until_ms) {
                    const auto clean_tail = wake_sess->has_dpdfnet_branch()
                        ? wake_sess->recent_dpdfnet_audio_16k(run_n)
                        : std::vector<float>{};
                    const auto raw_tail = wake_sess->recent_audio_16k(run_n);
                    if (!clean_tail.empty()) {
                        fu_vad_buf.insert(fu_vad_buf.end(), clean_tail.begin(), clean_tail.end());
                    } else {
                        for (int16_t s : raw_tail) fu_vad_buf.push_back(static_cast<float>(s) / 32768.0f);
                    }
                    if (!fu_in_speech) {
                        fu_preroll_pcm.insert(fu_preroll_pcm.end(), raw_tail.begin(), raw_tail.end());
                        if (fu_preroll_pcm.size() > 4096) {
                            fu_preroll_pcm.erase(fu_preroll_pcm.begin(),
                                                 fu_preroll_pcm.end() - static_cast<std::ptrdiff_t>(4096));
                        }
                    } else {
                        fu_speech_pcm.insert(fu_speech_pcm.end(), raw_tail.begin(), raw_tail.end());
                    }
                    constexpr size_t kVWin = llama_voice::SileroVadModel::kWindowSamples; // 512 (32 ms)
                    size_t vpos = 0;
                    while (vpos + kVWin <= fu_vad_buf.size()) {
                        const float vp = state.vad.process_chunk(
                            std::span<const float>(fu_vad_buf.data() + vpos, kVWin), fu_vad_state);
                        vpos += kVWin;
                        if (vp >= state.vad_threshold) {
                            if (!fu_in_speech) {
                                fu_in_speech  = true;
                                fu_speech_pcm = fu_preroll_pcm;
                                fu_preroll_pcm.clear();
                            }
                            ++fu_speech_chunks;
                            fu_sil_chunks = 0;
                        } else if (fu_in_speech) {
                            ++fu_sil_chunks;
                        }
                    }
                    if (vpos > 0) fu_vad_buf.erase(fu_vad_buf.begin(), fu_vad_buf.begin() + static_cast<std::ptrdiff_t>(vpos));

                    const bool ready_eval = fu_in_speech &&
                        ((fu_speech_chunks >= 22) || (fu_speech_chunks >= 6 && fu_sil_chunks >= 10));
                    if (ready_eval && fu_speech_pcm.size() >= 4800) {
                        const auto fu_clean = wake_sess->has_dpdfnet_branch()
                            ? wake_sess->recent_dpdfnet_audio_16k(fu_speech_pcm.size())
                            : std::vector<float>{};
                        auto fver = state.verify_followup_speech(fu_speech_pcm, fu_clean);
                        if (fver.accepted) {
                            state.consume_followup_window();
                            state.followup_triggers.fetch_add(1);
                            const std::string fu_model = !wake_primary_name.empty()
                                ? wake_primary_name
                                : (!state.wake.models().empty() ? state.wake.models().front().name : std::string("followup"));
                            if (wake_sess) wake_sess->mark_triggered(fu_model);
                            const std::string fu_post_wake = llama_voice::strip_leading_wake_phrase(
                                fver.stt_text, fu_model, state.wake_custom_phrases, /*from_wake_preroll=*/true);
                            const bool fu_is_wake_only = !fver.stt_text.empty() && fu_post_wake.empty();
                            int  fu_handoff_ms_log = 0;
                            bool fu_has_cmd_log    = false;
                            if (fu_is_wake_only) {
                                // User said only the bare wake word ("Jarvis.") inside the post-TTS follow-up window:
                                // do NOT seed it as a completed command pre-roll (avoids 1,824 ms preroll-filler-hold!).
                                // Preserve onset only if active speech is already continuing at the clip tail.
                                bool fu_inc_wake = false;
                                auto fu_handoff = llama_voice::extract_one_breath_wake_handoff(
                                    fu_speech_pcm, "", fu_model, /*settle_delay_ms=*/0,
                                    state.wake_preroll_ms, /*is_vad_spotter=*/false, /*is_weak_or_nearmiss=*/false,
                                    state.wake_custom_phrases, &fu_inc_wake);
                                state.begin_wake_handoff_capture(fu_handoff, /*has_cmd=*/false, fu_inc_wake);
                                fu_handoff_ms_log = static_cast<int>(fu_handoff.size() / 16u);
                            } else {
                                const bool fu_inc_wake = (!fu_post_wake.empty() && fu_post_wake != fver.stt_text);
                                const std::string fu_verified_cmd = fu_inc_wake ? fu_post_wake : fver.stt_text;
                                state.seed_wake_handoff_pcm16(fu_speech_pcm, fu_verified_cmd, fver.stt_logprob, /*has_cmd=*/true, fu_inc_wake);
                                fu_handoff_ms_log = static_cast<int>(fu_speech_pcm.size() / 16u);
                                fu_has_cmd_log    = true;
                            }
                            wake_handoff_capture = true;
                            wake_detected        = true;
                            state.record_wake_state(0.45f, fver.verified_owner, fver.speaker, fver.speaker_cos, fu_model, "followup", fver.speaker_emb);
                            state.record_wake_voxlock_ref(fver.verified_owner ? fver.speaker : "unknown", fu_speech_pcm);
                            llama_voice::WakeWordDetection fdet;
                            fdet.model        = fu_model;
                            fdet.probability  = 0.45f;
                            fdet.from_dpdfnet = wake_sess->has_dpdfnet_branch();
                            fdet.from_filtered = fdet.from_dpdfnet;
                            state.log_wake_detection(fdet, fu_speech_pcm, &fver);
                            {
                                llama_voice::WakeAsrTurnRecord trec;
                                trec.time        = ServerState::current_local_iso_time();
                                trec.kind        = "wake";
                                trec.model       = fu_model;
                                trec.source      = "followup";
                                trec.accepted    = true;
                                trec.reason      = fver.reason;
                                trec.peak        = 0.45f;
                                trec.speaker     = fver.speaker;
                                trec.speaker_cos = fver.speaker_cos;
                                trec.wake_stt    = fver.stt_text;
                                trec.handoff_ms  = fu_handoff_ms_log;
                                trec.has_cmd     = fu_has_cmd_log;
                                trec.total_ms    = fver.ms;
                                state.wake_asr_log.record(std::move(trec));
                            }
                            char fjson[256];
                            std::snprintf(fjson, sizeof(fjson), "{\"name\":\"%s\",\"timestamp\":%lld}",
                                          json_escape(fu_model).c_str(), static_cast<long long>(fu_now));
                            std::fprintf(stderr,
                                         "[Wyoming Wake] FOLLOW-UP TRIGGER %s (spk=%s:%.2f, wcos=%.2f, stt=%s, %.1f ms)\n",
                                         fu_model.c_str(), fver.speaker.c_str(), fver.speaker_cos,
                                         fver.wake_speaker_cos, fver.stt_text.c_str(), fver.ms);
                            reset_followup_vad();
                            state.trigger_wake_prewarm();
                            if (!wyoming_write_event(fd, "detection", fjson)) break;
                        } else {
                            state.followup_chatter_drops.fetch_add(1);
                            std::fprintf(stderr,
                                         "[Wyoming Wake] FOLLOW-UP DROP (reason=%s, spk=%s:%.2f, wcos=%.2f, stt=%s, %.1f ms)\n",
                                         fver.reason.c_str(), fver.speaker.c_str(), fver.speaker_cos,
                                         fver.wake_speaker_cos,
                                         fver.stt_text.empty() ? "-" : fver.stt_text.c_str(), fver.ms);
                            reset_followup_vad();
                            fu_cooldown_until_ms = fu_now + 1200;
                        }
                    } else if (fu_in_speech && fu_sil_chunks >= 12 && fu_speech_chunks < 6) {
                        reset_followup_vad(); // Short click/cough < 192 ms
                    }
                } else if (fu_in_speech || !fu_vad_buf.empty()) {
                    reset_followup_vad();
                }

                // Stage-1B VAD-Gated Acoustic Wake Spotter (when openWakeWord did not fire & not in follow-up):
                // Catches accented, noisy (-3/-6 dB fan), and custom wake phrases while requiring a brief
                // preceding silence gap + cooldown so continuous TV speech never spams the GPU!
                const bool fu_window_on = state.is_followup_window_active(fu_now, playback_on);

                if (chunk_detected) {
                    if (wake_sess->has_dpdfnet_branch()) vs_prev_dpdf_total = wake_sess->total_dpdf_samples();
                    reset_vad_spotter(false);
                } else if (state.wake_vad_spotter && state.has_vad() && state.has_stt() &&
                           !fu_window_on && !(playback_on && !state.aec_enabled)) {
                    std::vector<float> clean_tail;
                    if (wake_sess->has_dpdfnet_branch()) {
                        const size_t cur_dpdf = wake_sess->total_dpdf_samples();
                        if (cur_dpdf > vs_prev_dpdf_total) {
                            clean_tail = wake_sess->recent_dpdfnet_audio_16k(cur_dpdf - vs_prev_dpdf_total);
                            vs_prev_dpdf_total = cur_dpdf;
                        }
                    }
                    const auto raw_tail = wake_sess->recent_audio_16k(run_n);
                    const bool vs_has_dual = wake_sess->has_dpdfnet_branch() && !clean_tail.empty();
                    std::vector<float> cur_clean;
                    if (vs_has_dual) {
                        cur_clean = std::move(clean_tail);
                        vs_vad_raw_buf.reserve(vs_vad_raw_buf.size() + raw_tail.size());
                        for (int16_t s : raw_tail) vs_vad_raw_buf.push_back(static_cast<float>(s) / 32768.0f);
                    } else if (!wake_sess->has_dpdfnet_branch()) {
                        cur_clean.resize(raw_tail.size());
                        for (size_t i = 0; i < raw_tail.size(); ++i) cur_clean[i] = static_cast<float>(raw_tail[i]) / 32768.0f;
                    }
                    vs_vad_buf.insert(vs_vad_buf.end(), cur_clean.begin(), cur_clean.end());
                    if (!vs_capturing) {
                        vs_preroll_clean.insert(vs_preroll_clean.end(), cur_clean.begin(), cur_clean.end());
                        if (vs_preroll_clean.size() > 9600) {
                            vs_preroll_clean.erase(vs_preroll_clean.begin(), vs_preroll_clean.end() - 9600);
                        }
                        vs_preroll_raw.insert(vs_preroll_raw.end(), raw_tail.begin(), raw_tail.end());
                        if (vs_preroll_raw.size() > 9600) {
                            vs_preroll_raw.erase(vs_preroll_raw.begin(), vs_preroll_raw.end() - 9600);
                        }
                    } else {
                        vs_speech_clean.insert(vs_speech_clean.end(), cur_clean.begin(), cur_clean.end());
                        vs_speech_raw.insert(vs_speech_raw.end(), raw_tail.begin(), raw_tail.end());
                    }
                    constexpr size_t kVWin = llama_voice::SileroVadModel::kWindowSamples;
                    size_t vpos = 0;
                    const float vs_start_th = std::min(0.36f, state.vad_threshold);
                    const float vs_cont_th  = std::min(0.24f, vs_start_th);
                    auto score_vad_quiet_boosted = [&](const float * ptr, llama_voice::SileroVadModel::State & st, float max_gain, float * out_rms = nullptr) -> float {
                        float tmp[kVWin];
                        double sum2 = 0.0;
                        for (size_t k = 0; k < kVWin; ++k) {
                            tmp[k] = ptr[k];
                            sum2 += static_cast<double>(ptr[k]) * static_cast<double>(ptr[k]);
                        }
                        const float rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(kVWin)));
                        if (out_rms) *out_rms = rms;
                        if (rms > 1.5e-3f && rms < 0.050f) {
                            const float gain = std::min(max_gain, 0.080f / rms);
                            for (size_t k = 0; k < kVWin; ++k) {
                                tmp[k] = std::clamp(tmp[k] * gain, -1.0f, 1.0f);
                            }
                        }
                        return state.vad.process_chunk(std::span<const float>(tmp, kVWin), st);
                    };
                    while (vpos + kVWin <= vs_vad_buf.size()) {
                        float clean_rms = 0.0f;
                        const float vp_clean = score_vad_quiet_boosted(vs_vad_buf.data() + vpos, vs_vad_state, 6.0f, &clean_rms);
                        float vp = vp_clean;
                        float frame_rms = clean_rms;
                        if (vs_has_dual && vpos + kVWin <= vs_vad_raw_buf.size()) {
                            float raw_rms = 0.0f;
                            const float vp_raw = score_vad_quiet_boosted(vs_vad_raw_buf.data() + vpos, vs_vad_raw_state, 4.0f, &raw_rms);
                            frame_rms = std::max(clean_rms, raw_rms);
                            if (vp_raw >= vs_start_th) {
                                vs_raw_cont_speech = std::min(100, vs_raw_cont_speech + 1);
                            } else {
                                vs_raw_cont_speech = 0;
                            }
                            // Dual clean+raw Silero VAD: prevents DPDFNet from blinding VAD-SPOTTER
                            // on quiet far-field calls while falling back to vp_clean under roaring fans!
                            if (vs_raw_cont_speech <= 40) {
                                vp = std::max(vp_clean, vp_raw);
                            }
                        }
                        vpos += kVWin;
                        if (!vs_capturing) {
                            // Foreground barge-in onset: detect a closer/louder speaker (+4 dB over trailing
                            // 1.5 s background RMS) even if preceding video/TV dialogue prevented a silence gap!
                            const bool barge_in_jump = (fu_now >= vs_cooldown_until_ms) &&
                                (vs_bg_rms_ema > 2.0e-3f) &&
                                (frame_rms >= vs_bg_rms_ema * 1.60f) &&
                                (frame_rms >= 0.045f);
                            if (vs_bg_rms_ema <= 0.0f) vs_bg_rms_ema = frame_rms;
                            else vs_bg_rms_ema = 0.96f * vs_bg_rms_ema + 0.04f * frame_rms;

                            auto arm_capture = [&]() {
                                vs_capturing     = true;
                                vs_speech_clean  = vs_preroll_clean;
                                vs_speech_raw    = vs_preroll_raw;
                                vs_preroll_clean.clear();
                                vs_preroll_raw.clear();
                                vs_speech_chunks = 2;
                                vs_sil_chunks    = 0;
                            };
                            // Schmitt onset: arm on 2 consecutive >= vs_start_th OR strong peak >= 0.50 + hold >= vs_cont_th
                            if (vp >= vs_start_th) {
                                ++vs_pre_blip_chunks;
                                if (vs_pre_blip_chunks >= 2) {
                                    if (vs_pre_sil_chunks >= 3 || barge_in_jump) {
                                        arm_capture();
                                    } else {
                                        vs_pre_sil_chunks = 0;
                                    }
                                }
                            } else if (vs_pre_blip_chunks >= 1 && vp >= vs_cont_th) {
                                // Continuation frame right after onset >= 0.36 arms capture cleanly on quiet speech
                                ++vs_pre_blip_chunks;
                                if (vs_pre_blip_chunks >= 2) {
                                    if (vs_pre_sil_chunks >= 3 || barge_in_jump) {
                                        arm_capture();
                                    } else {
                                        vs_pre_sil_chunks = 0;
                                    }
                                }
                            } else {
                                vs_pre_blip_chunks = 0;
                                vs_pre_sil_chunks = std::min(16, vs_pre_sil_chunks + 1);
                            }
                        } else {
                            // Schmitt continuation hold: keep capturing while vp >= vs_cont_th (0.24)
                            if (vp >= vs_cont_th) {
                                ++vs_speech_chunks;
                                vs_sil_chunks = 0;
                            } else {
                                ++vs_sil_chunks;
                            }
                        }
                    }
                    if (vpos > 0) {
                        vs_vad_buf.erase(vs_vad_buf.begin(), vs_vad_buf.begin() + static_cast<std::ptrdiff_t>(vpos));
                        if (!vs_vad_raw_buf.empty()) {
                            const size_t r_er = std::min(vpos, vs_vad_raw_buf.size());
                            vs_vad_raw_buf.erase(vs_vad_raw_buf.begin(), vs_vad_raw_buf.begin() + static_cast<std::ptrdiff_t>(r_er));
                            if (vs_vad_raw_buf.size() > vs_vad_buf.size() + 4096) {
                                vs_vad_raw_buf.erase(vs_vad_raw_buf.begin(), vs_vad_raw_buf.end() - static_cast<std::ptrdiff_t>(vs_vad_buf.size()));
                            }
                        }
                    }

                    // Allow up to 52 continuous speech frames (~1.66 s + 0.32 s preroll = ~1.98 s)
                    // so full one-breath far-field commands ("Jarvis, turn on the closet.") are never sliced
                    // mid-word before Cohere verification; paused wakes ("Jarvis...") still fire immediately at sil>=6.
                    const bool vs_ready = vs_capturing &&
                        ((vs_speech_chunks >= 52) || (vs_speech_chunks >= 6 && vs_sil_chunks >= 6));
                    if (vs_ready && vs_speech_clean.size() >= 4800) {
                        if (fu_now < vs_cooldown_until_ms) {
                            if (vs_debug) {
                                std::fprintf(stderr, "[Wyoming Wake] VAD-SPOTTER COOLDOWN-SKIP (sp=%d sil=%d rem=%lldms)\n",
                                             vs_speech_chunks, vs_sil_chunks,
                                             static_cast<long long>(vs_cooldown_until_ms - fu_now));
                            }
                            reset_vad_spotter(false);
                        } else {
                            const std::string vs_model = !wake_primary_name.empty()
                                ? wake_primary_name
                                : (!state.wake.models().empty() ? state.wake.models().front().name : std::string("custom"));
                            state.wake_vad_checked.fetch_add(1);
                            auto vver = state.verify_vad_spotter(vs_model, vs_speech_raw, vs_speech_clean, playback_on);
                            if (vver.accepted) {
                                if (!emit_vad_spotter_detection(vs_model, vver, fu_now, /*is_eos_flush=*/false)) break;
                            } else {
                                if (vs_debug) {
                                    std::fprintf(stderr,
                                                 "[Wyoming Wake] VAD-SPOTTER DROP (reason=%s, sp=%d, sil=%d, len=%.2fs, spk=%s:%.2f, lp=%.2f, stt=%s, %.1f ms)\n",
                                                 vver.reason.c_str(), vs_speech_chunks, vs_sil_chunks,
                                                 static_cast<double>(vs_speech_clean.size()) / 16000.0,
                                                 vver.speaker.c_str(), vver.speaker_cos, vver.stt_logprob,
                                                 vver.stt_text.empty() ? "-" : vver.stt_text.c_str(), vver.ms);
                                }
                                // Brief non-speech room noise blips (stt="") get a short 400 ms cooldown + stay armed
                                // so a real far-field utterance 1-2 s later is never blinded; actual speech (TV/meeting)
                                // keeps the full wake_vad_cooldown_s (2.0 s) and requires a fresh silence pause.
                                const bool non_speech_blip = vver.stt_text.empty();
                                reset_vad_spotter(non_speech_blip);
                                vs_cooldown_until_ms = fu_now + (non_speech_blip
                                    ? 400
                                    : static_cast<int64_t>(state.wake_vad_cooldown_s * 1000.0f));
                            }
                        }
                    } else if (vs_capturing && vs_sil_chunks >= 10 && vs_speech_chunks < 8) {
                        reset_vad_spotter(true); // Short click/noise < 256 ms
                    }
                } else {
                    if (wake_sess->has_dpdfnet_branch()) vs_prev_dpdf_total = wake_sess->total_dpdf_samples();
                    if (vs_capturing) reset_vad_spotter(false);
                }
            }
        } else if (ev.type == "audio-stop" && wake_active) {
            if (!wake_detected && state.wake_vad_spotter && state.has_vad() && state.has_stt() &&
                vs_capturing && vs_speech_chunks >= 6 && vs_speech_clean.size() >= 4800) {
                const int64_t stop_now = ServerState::now_ms();
                const bool playback_on = state.is_playback_active();
                if (stop_now >= vs_cooldown_until_ms && !(playback_on && !state.aec_enabled)) {
                    const std::string vs_model = !wake_primary_name.empty()
                        ? wake_primary_name
                        : (!state.wake.models().empty() ? state.wake.models().front().name : std::string("custom"));
                    state.wake_vad_checked.fetch_add(1);
                    auto vver = state.verify_vad_spotter(vs_model, vs_speech_raw, vs_speech_clean, playback_on);
                    if (vver.accepted) {
                        if (!emit_vad_spotter_detection(vs_model, vver, stop_now, /*is_eos_flush=*/true)) break;
                    } else if (vs_debug) {
                        std::fprintf(stderr,
                                     "[Wyoming Wake] VAD-SPOTTER EOS-DROP (reason=%s, sp=%d, sil=%d, stt=%s)\n",
                                     vver.reason.c_str(), vs_speech_chunks, vs_sil_chunks,
                                     vver.stt_text.empty() ? "-" : vver.stt_text.c_str());
                    }
                }
            }
            if (!wake_detected) {
                if (!wyoming_write_event(fd, "not-detected", "{}")) break;
            }
            wake_active   = false;
            wake_detected = false;
        } else if (ev.type == "audio-start" && asr_active) {
            release_asr_filter();
            double v = 0.0;
            asr_rate  = json_get_number(ev.data_json, "rate", v) ? static_cast<uint32_t>(v) : 16000;
            asr_width = json_get_number(ev.data_json, "width", v) ? static_cast<uint32_t>(v) : 2;
            asr_ch    = json_get_number(ev.data_json, "channels", v) ? static_cast<uint32_t>(v) : 1;
            asr_samples.clear();
            asr_clean_samples.clear();
            asr_pcm16.clear();
            asr_vad_state.reset();
            for (auto & pst : asr_vad_phase_states) pst.reset();
            asr_vad_prev_frame.fill(0.0f);
            asr_vad_has_prev_frame = false;
            {
                llama_voice::WyomingEosConfig ecfg;
                ecfg.start_threshold       = state.vad_threshold;
                ecfg.continue_threshold    = std::max(0.15f, state.vad_threshold * 0.60f);
                ecfg.eos_silence_ms        = state.wyoming_vad_silence_ms;
                ecfg.no_speech_timeout_ms  = static_cast<int>(state.wyoming_vad_timeout_s * 1000.0f);
                ecfg.smart_eos_enabled     = state.wyoming_smart_eos_active();
                ecfg.smart_eos_peek_ms     = state.wyoming_smart_eos_ms;
                ecfg.smart_eos_dangling_ms = state.wyoming_smart_eos_dangling_ms;
                asr_eos.configure(ecfg);
            }
            asr_vad_buf.clear();
            asr_vad_preroll.clear();
            asr_vad_in_speech  = false;
            asr_vad_hangover   = 0;
            asr_vad_speech_cnt = 0;
            asr_vad_soft_cnt   = 0;
            asr_vad_max_prob   = 0.0f;
            asr_stt_pushed     = 0;
            has_smart_peek_res = false;
            smart_peek_res     = {};
            asr_first_chunk               = true;
            asr_had_wake_preroll          = false;
            asr_preroll_includes_wake     = false;
            asr_preroll_speech_cnt        = 0;
            asr_post_preroll_speech       = false;
            asr_handoff_ms_cur            = 0;
            asr_has_cmd_cur               = false;
            wyo_srota_stream.reset();
            wyo_srota_fed_preroll         = false;
            wyo_srota_last_eval_sil_ms    = -1;
            wyo_srota_last_eot            = 0.0f;
            asr_spk_leave.reset();
            asr_wake_ref_emb.clear();
            asr_wake_ref_name.clear();
            asr_spk_leave_trimmed    = false;
            asr_has_direct_wake      = false;
            asr_is_cont_followup     = false;
            asr_vl_has_snap          = false;
            asr_vl_enr_snap          = {};
            asr_vl_ref_snap.clear();
            asr_vl_spk_snap.clear();
            asr_vl_head_rescued      = false;
            if (state.has_speaker_id()) {
                asr_has_direct_wake = state.get_recent_wake_speaker_emb(15.0, asr_wake_ref_emb, asr_wake_ref_name);
                if (!asr_has_direct_wake) {
                    asr_is_cont_followup = state.get_recent_conv_speaker_emb(90.0, asr_wake_ref_emb, asr_wake_ref_name);
                }
            }
            if (state.wake_voxlock_active()) {
                state.snapshot_wake_voxlock(
                    asr_has_direct_wake ? 15.0 : 90.0, asr_wake_ref_name,
                    asr_vl_has_snap, asr_vl_enr_snap, asr_vl_ref_snap, asr_vl_spk_snap);
            }
            asr_spk_leave_next_check = asr_spk_leave.config().min_arm_samples;
            pending_wake_handoff_text.clear();
            pending_wake_handoff_lp       = -10.0f;
            pending_wake_handoff_has_cmd  = false;
            pending_wake_handoff_inc_wake = false;
            wyo_asr_aec_cursor = llama_voice::dsp::PlaybackRefRing::kCursorAuto;
            if (wyo_asr_dereverb) wyo_asr_dereverb->reset();
            pending_wake_preroll = ((state.wake_preroll_ms > 0 || state.wake_followup_s > 0.0f) && asr_rate == 16000)
                ? state.consume_wake_handoff_pcm16(
                      2200, &pending_wake_handoff_text, &pending_wake_handoff_lp,
                      &pending_wake_handoff_has_cmd, &pending_wake_handoff_inc_wake)
                : std::vector<int16_t>{};
            if (asr_is_cont_followup || !asr_has_direct_wake) {
                state.trigger_wake_prewarm();
            }
            if (state.has_stt() && asr_rate == 16000) {
                if (state.iso_is_coupled_dpdfnet_16k()) {
                    if (!wyo_dpdf_state) wyo_dpdf_state = state.dpdfnet.make_state();
                    state.dpdfnet.stream_reset(*wyo_dpdf_state, 16000);
                    dpdf_coupled = true;
                    if (!state.stt_is_whisper) {
                        stt_stream_acq = state.stt_stream_acquire();
                    }
                } else if (!state.has_any_audio_filter() && !state.stt_is_whisper) {
                    stt_stream_acq = state.stt_stream_acquire();
                }
            }
        } else if (ev.type == "audio-chunk" && asr_active) {
            if (asr_width == 2 && asr_ch >= 1 && !ev.payload.empty()) {
                const size_t frames = ev.payload.size() / (2u * asr_ch);
                const int16_t * p16 = reinterpret_cast<const int16_t *>(ev.payload.data());
                std::vector<int16_t> chunk_mono;
                if (state.beamform_enabled && asr_ch >= 2 && asr_ch <= 8) {
                    if (!wyo_asr_bf || wyo_asr_bf->config().channels != static_cast<int>(asr_ch) ||
                        wyo_asr_bf->config().sample_rate != static_cast<int>(asr_rate)) {
                        auto bcfg = state.beamform_cfg;
                        bcfg.channels    = static_cast<int>(asr_ch);
                        bcfg.sample_rate = static_cast<int>(asr_rate);
                        wyo_asr_bf = std::make_unique<llama_voice::dsp::MultiMicBeamformer>(bcfg);
                    }
                    chunk_mono = wyo_asr_bf->process_interleaved_pcm16(std::span<const int16_t>(p16, frames * asr_ch));
                } else {
                    chunk_mono.resize(frames);
                    for (size_t i = 0; i < frames; ++i) {
                        int32_t acc_i = 0;
                        for (uint32_t c = 0; c < asr_ch; ++c) acc_i += p16[i * asr_ch + c];
                        chunk_mono[i] = static_cast<int16_t>(acc_i / static_cast<int32_t>(asr_ch));
                    }
                }
                if (chunk_mono.empty()) continue;
                const bool this_was_first_chunk = asr_first_chunk;
                if (asr_first_chunk) {
                    asr_first_chunk = false;
                    if (!pending_wake_preroll.empty() && asr_rate == 16000) {
                        auto stitched = ServerState::dedup_preroll_overlap(pending_wake_preroll, chunk_mono);
                        pending_wake_preroll.clear();
                        if (!stitched.empty()) {
                            asr_had_wake_preroll      = true;
                            asr_preroll_includes_wake = pending_wake_handoff_inc_wake;
                            const int preroll_vad_frames = static_cast<int>(stitched.size() / llama_voice::SileroVadModel::kWindowSamples);
                            const bool has_preroll_cmd   = pending_wake_handoff_has_cmd || !pending_wake_handoff_text.empty();
                            asr_handoff_ms_cur           = static_cast<int>(stitched.size() / 16u);
                            asr_has_cmd_cur              = has_preroll_cmd;
                            asr_eos.set_wake_preroll_info(preroll_vad_frames, has_preroll_cmd);
                            std::fprintf(stderr, "[Wyoming ASR] Prepended %.0f ms one-breath wake handoff pre-roll (vad_frames=%d, has_cmd=%d, inc_wake=%d)\n",
                                         static_cast<double>(stitched.size()) / 16.0, preroll_vad_frames,
                                         has_preroll_cmd ? 1 : 0, asr_preroll_includes_wake ? 1 : 0);
                            stitched.insert(stitched.end(), chunk_mono.begin(), chunk_mono.end());
                            chunk_mono = std::move(stitched);
                        }
                    }
                }
                if (wyo_asr_aec && asr_rate == 16000 && state.playback_ref_ring.is_playing(ServerState::now_ms()) && !chunk_mono.empty()) {
                    std::vector<float> ref_f;
                    state.playback_ref_ring.read_reference(wyo_asr_aec_cursor, chunk_mono.size(), ServerState::now_ms(), ref_f);
                    std::vector<int16_t> ref_pcm(ref_f.size());
                    for (size_t i = 0; i < ref_f.size(); ++i) {
                        ref_pcm[i] = static_cast<int16_t>(std::lround(std::clamp(ref_f[i] * 32767.0f, -32768.0f, 32767.0f)));
                    }
                    auto aec_out = wyo_asr_aec->process_pcm16(chunk_mono, ref_pcm);
                    if (!aec_out.empty()) {
                        chunk_mono = std::move(aec_out);
                        state.update_live_aec_stats(wyo_asr_aec->stats());
                    }
                }
                if (wyo_asr_dereverb && asr_rate == 16000 && !chunk_mono.empty()) {
                    auto dr_out = wyo_asr_dereverb->process_pcm16(chunk_mono);
                    if (dr_out.empty()) continue;
                    chunk_mono = std::move(dr_out);
                }
                const size_t eff_frames = chunk_mono.size();
                const size_t base       = asr_samples.size();
                asr_samples.resize(base + eff_frames);
                for (size_t i = 0; i < eff_frames; ++i) {
                    asr_samples[base + i] = static_cast<float>(chunk_mono[i]) / 32768.0f;
                }
                const bool need_pcm_filter = (dpdf_coupled || state.has_any_audio_filter()) && asr_rate == 16000;
                if (dpdf_coupled && !chunk_mono.empty()) {
                    auto clean_pop = state.dpdfnet.stream_push_and_pop_f32(chunk_mono, *wyo_dpdf_state, state.audio_filter_blend);
                    if (!clean_pop.empty()) {
                        feed_coupled_asr_audio(clean_pop);
                    }
                } else if (need_pcm_filter && !chunk_mono.empty()) {
                    if (state.has_isolator()) {
                        if (asr_pcm16.empty() && !iso_acq) {
                            iso_acq = state.iso_stream_acquire();
                        }
                        asr_pcm16.insert(asr_pcm16.end(), chunk_mono.begin(), chunk_mono.end());
                        if (iso_acq) {
                            state.iso_stream_push_locked(chunk_mono);
                        }
                    } else if (state.audio_filter) {
                        if (asr_pcm16.empty() && !filter_acq) {
                            filter_acq = state.audio_filter->acquire();
                        }
                        asr_pcm16.insert(asr_pcm16.end(), chunk_mono.begin(), chunk_mono.end());
                        if (filter_acq && !state.audio_filter->feed(chunk_mono, asr_pcm16.size() * sizeof(int16_t))) {
                            release_asr_filter();
                        }
                    }
                } else if (stt_stream_acq && eff_frames > 0) {
                    state.stt_stream_push_locked(std::span<const float>(asr_samples.data() + base, eff_frames));
                    asr_stt_pushed += eff_frames;
                }
                if (!dpdf_coupled && state.wyoming_server_vad_active() && asr_rate == 16000 && eff_frames > 0) {
                    feed_uncoupled_asr_eos(std::span<const float>(asr_samples.data() + base, eff_frames));
                }
                if (this_was_first_chunk) {
                    asr_preroll_speech_cnt = asr_vad_speech_cnt;
                } else if (asr_vad_speech_cnt > asr_preroll_speech_cnt + 2) {
                    asr_post_preroll_speech = true;
                }
                if (state.wyoming_server_vad_active() && asr_eos.finished()) {
                    const auto dec = asr_eos.decision();
                    // INC-033: Never force-skip STT on kNoSpeechTimeout if Silero VAD saw sustained quiet
                    // speech (>= 5 soft frames or >= 3 speech frames with max_prob >= 0.20), while keeping
                    // isolated 1-2 frame room-noise blips across 15 s cleanly rejected as vad:no-speech.
                    const bool no_speech = (dec == llama_voice::WyomingEosDecision::kNoSpeechTimeout) &&
                                           (asr_vad_max_prob < 0.20f ||
                                            (asr_vad_speech_cnt < 3 && asr_vad_soft_cnt < 5));
                    if (!finalize_wyoming_asr(llama_voice::WyomingEosTracker::decision_name(dec), no_speech)) break;
                } else if (state.wyoming_server_vad_active() && asr_eos.in_command() &&
                           state.has_speaker_id() && (!asr_wake_ref_emb.empty() || !asr_wake_ref_name.empty()) &&
                           asr_rate == 16000 && asr_samples.size() >= asr_spk_leave_next_check) {
                    static const bool live_spk_leave_enabled = []() {
                        const char * e = std::getenv("GGML_ARIFI_ASR_SPEAKER_LEAVE");
                        return !(e && std::strcmp(e, "0") == 0);
                    }();
                    static const bool live_vl_eos_enabled = []() {
                        const char * e = std::getenv("GGML_ARIFI_LIVE_VOXLOCK_EOS");
                        return !(e && std::strcmp(e, "0") == 0);
                    }();
                    const auto & scfg = asr_spk_leave.config();
                    asr_spk_leave_next_check = asr_samples.size() + scfg.step_samples;
                    if (live_spk_leave_enabled && asr_samples.size() >= scfg.min_arm_samples) {
                        auto calc_rms = [](std::span<const float> s) -> float {
                            if (s.empty()) return 0.0f;
                            double sq = 0.0;
                            for (float x : s) sq += static_cast<double>(x) * static_cast<double>(x);
                            return static_cast<float>(std::sqrt(sq / static_cast<double>(s.size())));
                        };
                        if (!asr_spk_leave.head_checked()) {
                            const size_t head_n = std::min(asr_samples.size(), scfg.head_samples);
                            float hcos = state.score_audio_against_wake_speaker_locked(
                                std::span<const float>(asr_samples.data(), head_n), asr_wake_ref_emb, asr_wake_ref_name);
                            // INC-050 simultaneous-overlap head rescue: if loud competing speech (TV/Quran)
                            // overlapped the opening command so raw head_cos < min_head_cos, isolate ONLY the
                            // short opening window with VoxLock once (~400 ms CPU, 0 VRAM) to confirm whether
                            // the target speaker actually spoke underneath the competing audio!
                            if (hcos < scfg.min_head_cos && live_vl_eos_enabled && state.wake_voxlock_active() &&
                                asr_vl_has_snap && head_n >= 4800u) {
                                std::string vl_spk = asr_vl_spk_snap.empty() ? "wake_speaker" : asr_vl_spk_snap;
                                if (state.resolve_voxlock_enrollment(asr_vl_enr_snap, asr_vl_ref_snap, vl_spk)) {
                                    std::vector<float> iso_head;
                                    {
                                        std::lock_guard<std::mutex> vlk(state.voxlock_mu);
                                        iso_head = state.voxlock.isolate(
                                            std::span<const float>(asr_samples.data(), head_n), 16000, asr_vl_enr_snap);
                                    }
                                    if (iso_head.size() >= 4800u) {
                                        const float raw_hrms = calc_rms(std::span<const float>(asr_samples.data(), head_n));
                                        const float iso_hrms = calc_rms(iso_head);
                                        const float iso_hcos = state.score_audio_against_wake_speaker_locked(
                                            iso_head, asr_wake_ref_emb, asr_wake_ref_name);
                                        // Only rescue head if VoxLock preserved real target-speaker energy (>= 28% RMS)
                                        // AND raised WeSpeaker similarity cleanly above 0.40 (prevents attenuated
                                        // background speech from self-confirming via spectral masking bias).
                                        if (iso_hrms >= std::max(scfg.min_window_rms, raw_hrms * 0.28f) &&
                                            iso_hcos >= std::max(0.40f, hcos + 0.12f)) {
                                            std::fprintf(stderr,
                                                         "[Wyoming ASR] VoxLock overlap head rescue (%s: raw %.2f -> iso %.2f, rms %.3f/%.3f)\n",
                                                         vl_spk.c_str(), hcos, iso_hcos, iso_hrms, raw_hrms);
                                            hcos = iso_hcos;
                                            asr_vl_head_rescued = true;
                                        }
                                    }
                                }
                            }
                            asr_spk_leave.set_head_cos(hcos);
                        }
                        if (asr_samples.size() >= scfg.window_samples) {
                            const size_t wstart = asr_samples.size() - scfg.window_samples;
                            std::span<const float> wsp(asr_samples.data() + wstart, scfg.window_samples);
                            const float wrms = calc_rms(wsp);
                            if (wrms >= scfg.min_window_rms) {
                                const float wcos = state.score_audio_against_wake_speaker_locked(
                                    wsp, asr_wake_ref_emb, asr_wake_ref_name);
                                if (asr_spk_leave.observe_window(wstart, asr_samples.size(), wrms, wcos)) {
                                    const size_t cut = std::min(asr_spk_leave.trim_end_sample(), asr_samples.size());
                                    std::fprintf(stderr,
                                                 "[Wyoming ASR] Live speaker-leave EOS%s (%.2fs->%.2fs, head=%.2f, tail=%.2f)\n",
                                                 asr_spk_leave.unconfirmed_triggered() ? " [unconfirmed-overlap]" : "",
                                                 static_cast<double>(asr_samples.size()) / 16000.0,
                                                 static_cast<double>(cut) / 16000.0,
                                                 asr_spk_leave.head_cos(), wcos);
                                    asr_samples.resize(cut);
                                    if (asr_clean_samples.size() > cut) asr_clean_samples.resize(cut);
                                    if (asr_pcm16.size() > cut) asr_pcm16.resize(cut);
                                    has_smart_peek_res    = false;
                                    asr_spk_leave_trimmed = true;
                                    if (!finalize_wyoming_asr("server-vad:speaker-leave", false)) break;
                                }
                            }
                        }
                    }
                }
            }
        } else if (ev.type == "audio-stop" && asr_active) {
            if (!finalize_wyoming_asr("client-stop", false)) break;
        } else if (ev.type == "synthesize" && wyo_tts.should_handle_oneshot_synthesize()) {
            std::string text, req_voice, req_lang;
            (void) json_get_string(ev.data_json, "text", text);
            (void) json_get_string(ev.data_json, "name", req_voice);
            (void) json_get_string(ev.data_json, "language", req_lang);
            const std::string norm_lang = llama_voice::VoiceDirectives::normalize_tts_language(req_lang);
            voice_name      = req_voice.empty() ? port_def_voice : req_voice;
            wyo_active_mood.clear();
            wyo_active_expr.clear();
            wyo_active_instruct.clear();
            wyo_reply_breeze = false;
            wyo_reply_seed   = state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed);
            wyo_tail_hold.clear();
            // Only lock Wyoming request language when explicitly non-English, since Home Assistant sends
            // "en" by default even when the assistant answers a multilingual question in French/Spanish/Italian.
            wyo_active_lang = (!norm_lang.empty() && norm_lang != "en") ? norm_lang : std::string{};
            audio_started   = false;
            const auto probe_dir = llama_voice::VoiceDirectives::parse_segments(text);
            const size_t spoken_n = llama_voice::StreamChunker::spoken_char_count(text);
            // Breeze-TTS-2 is causal streaming with constant KV memory: keep cohesive multi-sentence replies
            // up to 240 spoken chars in one continuous pass so emotion/cadence never jumps mid-reply.
            // OmniVoice/Reverb stays capped at max_oneshot_chars (155) for bounded diffusion scratch.
            const bool breeze_cohesive = (causal_stream_engine_for(text) == 1) && (spoken_n <= 240u);
            const bool use_low_ttfa = spoken_n > (probe_dir.had_directives ? 160u : 115u);
            const std::vector<std::string> clauses = breeze_cohesive
                ? std::vector<std::string>{text}
                : llama_voice::StreamChunker::split_for_synthesis(text, {}, use_low_ttfa);
            if (!speak_clauses_pipelined(clauses)) break;
            if (!flush_wyo_tail()) break;
            if (!text.empty()) state.record_agent_turn(llama_voice::VoiceDirectives::strip_directives(text));
            if (audio_started) {
                if (!wyoming_write_event(fd, "audio-stop")) break;
                audio_started = false;
            }
        } else if (ev.type == "synthesize" && !wyo_tts.should_handle_oneshot_synthesize()) {
            // Home Assistant sends a backwards-compatibility Synthesize event between
            // SynthesizeChunk and SynthesizeStop; streaming servers MUST ignore it so
            // the utterance is not synthesized twice.
        } else if (ev.type == "synthesize-start") {
            std::string req_voice, req_lang;
            (void) json_get_string(ev.data_json, "name", req_voice);
            (void) json_get_string(ev.data_json, "language", req_lang);
            const std::string norm_lang = llama_voice::VoiceDirectives::normalize_tts_language(req_lang);
            voice_name      = req_voice.empty() ? port_def_voice : req_voice;
            wyo_active_mood.clear();
            wyo_active_expr.clear();
            wyo_active_instruct.clear();
            wyo_reply_breeze = false;
            wyo_reply_seed   = state.resolve_sampler_seed(state.default_reverb_opts.sampler.seed);
            wyo_tail_hold.clear();
            wyo_active_lang = (!norm_lang.empty() && norm_lang != "en") ? norm_lang : std::string{};
            audio_started   = false;
            wyo_tts.on_start();
        } else if (ev.type == "synthesize-chunk" && wyo_tts.is_streaming()) {
            std::string chunk;
            if (json_get_string(ev.data_json, "text", chunk)) {
                bool wyo_ok = true;
                std::string ready = wyo_tts.on_chunk(chunk);
                while (!ready.empty()) {
                    // Belt-and-suspenders cap: never hand a >max_oneshot_chars clause to OmniVoice/Reverb in one pass
                    if (llama_voice::StreamChunker::spoken_char_count(ready) > llama_voice::StreamChunkerConfig{}.max_oneshot_chars) {
                        const auto sub = llama_voice::StreamChunker::split_for_synthesis(ready, {}, false);
                        if (!speak_clauses_pipelined(sub)) { wyo_ok = false; break; }
                        for (const auto & sc : sub) state.record_agent_turn(llama_voice::VoiceDirectives::strip_directives(sc));
                    } else {
                        if (!speak_clause(ready)) { wyo_ok = false; break; }
                        state.record_agent_turn(llama_voice::VoiceDirectives::strip_directives(ready));
                    }
                    ready = wyo_tts.on_chunk("");
                }
                if (!wyo_ok) break;
            }
        } else if (ev.type == "synthesize-stop" && wyo_tts.is_streaming()) {
            const auto rem_clauses = wyo_tts.on_stop();
            if (!speak_clauses_pipelined(rem_clauses)) break;
            if (!flush_wyo_tail()) break;
            for (const auto & rc : rem_clauses) state.record_agent_turn(llama_voice::VoiceDirectives::strip_directives(rc));
            if (audio_started) {
                if (!wyoming_write_event(fd, "audio-stop")) break;
                audio_started = false;
            }
            if (!wyoming_write_event(fd, "synthesize-stopped")) break;
        }
    }
    release_asr_filter();
    close_socket(fd);
}

std::vector<std::string> split_cmdline(const std::string & cmd) {
    std::vector<std::string> out;
    std::istringstream iss(cmd);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s [--reverb <reverb.gguf> --dac <higgs-dac.gguf> --voice <name=path|path>] "
        "[--kale <kale-nano.gguf>] [--stt <moonshine.gguf>] [--omni <mmproj-lfm3.gguf>] [--wake <openwakeword.gguf>] [options]\n"
        "Options:\n"
        "  --kale <kale-nano.gguf>    Enable Kale-TTS Nano CPU fast-path (10 built-in voices)\n"
        "  --qwen3-tts <talker.gguf>  Enable Engine #20 Qwen3-TTS-12Hz expressive TTS (OpenAI /v1/audio/speech instructions)\n"
        "  --qwen3-dec <decoder.gguf> Qwen3-TTS 12 Hz speech decoder GGUF (auto-detected in same dir if omitted)\n"
        "  --lazy-qwen3-tts           Lazy-load Qwen3-TTS on first request (default: true, 0 MB idle RAM/VRAM)\n"
        "  --hot-qwen3-tts            Keep Qwen3-TTS resident at boot\n"
        "  --qwen3-tts-cpu            Pin Qwen3-TTS to CPU backend (0 MiB VRAM)\n"
        "  --breeze-tts <model.gguf>  Enable Engine #21 Breeze-TTS-2 expressive actor TTS (Voice Design, inline (laugh)/(sigh), Voice Clone & Direction)\n"
        "  --breeze-dec <dec.gguf>    Shared 12 Hz speech decoder GGUF for Breeze-TTS-2 (auto-detected if omitted)\n"
        "  --breeze-enc <enc.gguf>    Mimi 12.5 Hz speech encoder GGUF for zero-Python Voice Clone/Direction (auto-detected)\n"
        "  --lazy-breeze-tts          Lazy-load Breeze-TTS-2 on first request (default: true, 0 MB idle RAM/VRAM)\n"
        "  --hot-breeze-tts           Keep Breeze-TTS-2 resident at boot\n"
        "  --breeze-tts-cpu           Pin Breeze-TTS-2 to CPU backend (0 MiB VRAM)\n"
        "  --stt <gguf>               Enable OpenAI /v1/audio/transcriptions + Wyoming ASR (Cohere Transcribe 2.0, Moonshine, or Whisper GGUF)\n"
        "  --stt-lang <code>          Default language ISO code for Cohere/Whisper multilingual STT (default: en; 'auto' for Cohere)\n"
        "  --stt-clean                Enable Cohere Transcribe 2.0 clean dictation mode by default (strips fillers/stutters)\n"
        "  --stt-word-timestamps      Enable 10 ms sub-word DP word timestamps by default for Cohere Transcribe 2.0\n"
        "  --stt-translate            Translate speech to English when using multilingual Whisper STT\n"
        "  --omni <mmproj.gguf>       Enable LFM3-Omni /v1/audio/embeddings audio encoder\n"
        "  --speaker-id <gguf>        Enable Wespeaker ResNet34 speaker verification & diarization\n"
        "  --speaker <name=wav>       Enroll a speaker from an audio file at startup (repeatable)\n"
        "  --speaker-dir <dir>        Directory to persist/reload enrolled .speaker biometric profiles\n"
        "  --speaker-memory-dir <dir> Directory for local ambiguity-gated per-speaker memory JSON (default: <speaker-dir>/memory)\n"
        "  --speaker-auto-adapt       Enable outlier-guarded continuous multi-room voiceprint adaptation on verified turns\n"
        "  --speaker-auto-guest       Enable automatic guest_NNN voice discovery for clean unrecognized speakers\n"
        "  --speaker-tag-transcript   Prepend [Name] to Wyoming ASR transcripts when speaker matches\n"
        "  --vad <silero-vad.gguf>    Enable native C++20 Silero VAD v5 GGUF (neural barge-in + enrollment gate)\n"
        "  --vad-threshold <float>    Silero VAD speech probability threshold (default: 0.45)\n"
        "  --wake <openwakeword.gguf> Enable native C++20 openWakeWord Wyoming wake-word server\n"
        "  --wake-threshold <float>   Raw wake-word probability threshold (default: 0.50)\n"
        "  --wake-filtered-threshold <f> Room-noise-filtered wake threshold (default: 0.40)\n"
        "  --wake-trigger-level <int> Consecutive frames above threshold to fire (default: 1)\n"
        "  --wake-refractory-s <f>    Refractory period in seconds after trigger (default: 2.0)\n"
        "  --wake-flag-file <path>    Optional dynamic threshold floor file (checked every 1s)\n"
        "  --wake-playback-flag-file <p> Optional flag file present during external TTS playback (100ms check)\n"
        "  --wake-playback-floor <f>  Wake threshold floor while playback flag is active (default: 0.60)\n"
        "  --wake-verify              Enable Stage-2 multi-factor wake verification (WeSpeaker + Moonshine)\n"
        "  --wake-verify-strong       Also run fail-open Moonshine+LLR homophone sanity veto on non-owner strong wakes\n"
        "  --wake-strong-threshold <f> Stage-1 prob above which Stage-2 skips phonetic check (default: 0.62)\n"
        "  --wake-owner-min-cos <f>   WeSpeaker cosine threshold for owner verification (default: 0.36)\n"
        "  --wake-block-speaker <nm>  Speaker profile name to hard-block as self/TTS voice (repeatable)\n"
        "  --wake-block-min-cos <f>   WeSpeaker cosine threshold to hard-block self voice (default: 0.48)\n"
        "  --wake-log-dir <dir>       Optional directory to append events.jsonl + WAV wake clips\n"
        "  --wake-denoise             Run always-on CPU DPDFNet dual-path inside Wyoming Wake (0 VRAM)\n"
        "  --wake-denoise-model <p>   Optional dedicated 16 kHz DPDFNet GGUF for wake (defaults to --audio-filter-model)\n"
        "  --wake-denoise-threshold <f> DPDFNet wake-word probability threshold (default: 0.40)\n"
        "  --wake-denoise-blend <f>   DPDFNet wet blend for wake branch 0..1 (default: 1.00)\n"
        "  --no-wake-agc              Disable post-DPDFNet Speech-Gated AGC on wake stream\n"
        "  --wake-agc-max-gain-db <f> Max post-DPDFNet AGC boost in dB for far-field voices (default: 15.0)\n"
        "  --wake-nearmiss-threshold <f> Speaker-agnostic soft-ear near-miss threshold (0 = off; e.g. 0.15)\n"
        "  --wake-nearmiss-min-logprob <f> Min Moonshine avg_logprob for near-miss rescue (default: -0.55)\n"
        "  --wake-nearmiss-cooldown-s <f> Cooldown in seconds between near-miss checks (default: 1.5)\n"
        "  --wake-followup-s <float>  Zero-wake post-reply follow-up window in seconds (0 = off; e.g. 7.0)\n"
        "  --wake-vad-spotter         Enable Stage-1B Silero VAD + Moonshine phonetic wake spotter (accents/noise/custom phrases)\n"
        "  --wake-phrases <csv>       Comma-separated custom wake phrases (auto-enables --wake-vad-spotter; e.g. \"hey jarvis,hey atlas\")\n"
        "  --wake-vad-min-logprob <f> Min Moonshine avg_logprob for VAD wake spotter (default: -0.68)\n"
        "  --wake-vad-cooldown-s <f>  Cooldown in seconds between VAD spotter checks (default: 2.0)\n"
        "  --wake-preroll-ms <ms>     One-breath wake-to-STT post-wake capture buffer in ms (default: 0)\n"
        "  --voice-context-file <p>   Atomically write latest speaker/wake/transcript JSON for HA sensors\n"
        "  --aec                      Enable native C++20 PBFDAF acoustic echo cancellation on live TTS playback\n"
        "  --aec-tail-ms <int>        AEC filter tail length in ms (default: 160)\n"
        "  --aec-delay-ms <int>       Fixed acoustic playback-to-mic delay in ms (default: 0 = online auto-lock)\n"
        "  --aec-res                  Enable per-bin spectral Residual Echo Suppressor (kills nonlinear BT distortion)\n"
        "  --beamform                 Enable zero-VRAM multi-mic GSC beamformer on >=2ch Wyoming Wake/STT streams\n"
        "  --beamform-angle <deg>     Target look azimuth in degrees for multi-mic beamformer (default: 0.0)\n"
        "  --beamform-spacing-mm <mm> Inter-mic spacing or circular diameter in mm (default: 65.0)\n"
        "  --beamform-circular        Use uniform circular array geometry instead of linear array\n"
        "  --dereverb                 Enable zero-VRAM causal Online WPE + Lebart dereverberation on Wyoming Wake/STT\n"
        "  --dereverb-strength <f>    Online dereverberation wet blend 0..1 (default: 0.85)\n"
        "  --dereverb-rt60 <sec>      Estimated room RT60 in seconds for late-tail suppression (default: 0.55)\n"
        "  --no-wake-room-filter      Disable dual-path RoomNoiseFilter on wake-word stream\n"
        "  --voice <[name=]path>      Load a .json or .voice Reverb speaker profile (repeatable)\n"
        "  --voices-dir <dir>         Auto-load all *.json and *.voice profiles in directory (and save cloned voices)\n"
        "  --cues-dir <dir>           Optional directory of nonverbal audio cues (<dir>/<voice>/<cue>.wav)\n"
        "  --clone-encoder <gguf>     Higgs Codec Encoder GGUF for on-demand POST /v1/audio/voices/clone (0 MB idle VRAM)\n"
        "  --default-voice <name>     Default voice name\n"
        "  --kale-default-voice <nm>  Default voice for kale-only --wyoming-bind ports\n"
        "  --http-host <ip>           HTTP bind host (default: 127.0.0.1; alias: --host)\n"
        "  --http-port <port>         OpenAI HTTP port, 0 to disable (default: 18208; alias: --port)\n"
        "  --api-key-file <path>      Optional Bearer secret file (or env VOICE_API_KEY; constant-time HTTP auth)\n"
        "  --health-check [url]       Probe /health with VOICE_API_KEY/--api-key-file and exit 0 on HTTP 200\n"
        "  --alias <name>             Optional model alias reported on GET /props (default: llama-voice)\n"
        "  --wyoming-host <ip>        Wyoming TCP bind host (default: 127.0.0.1)\n"
        "  --wyoming-port <port>      Wyoming TCP port, 0 to disable (default: 18207)\n"
        "  --wyoming-bind <role=addr> Repeatable role-scoped Wyoming listener (role=all|tts|reverb|kale|stt|wake, addr=host:port)\n"
        "  --no-wyoming-server-vad    Disable server-side Silero VAD end-of-speech (fall back to external client VAD)\n"
        "  --wyoming-vad-silence-ms <ms> Trailing silence to close Wyoming STT utterance (default: 800)\n"
        "  --wyoming-vad-timeout-s <f> Max seconds to wait before user starts speaking on Wyoming STT (default: 15.0)\n"
        "  --no-wyoming-smart-eos     Disable Adaptive Semantic Smart-EOS early turn closure on Wyoming STT\n"
        "  --wyoming-smart-eos-ms <ms> Trailing silence before single semantic Smart-EOS peek (default: 420)\n"
        "  --wyoming-smart-eos-dangling-ms <ms> Extended silence patience when Smart-EOS sees a mid-sentence pause (default: 1100)\n"
        "  --steps <int>              Default Reverb diffusion steps (default: 8)\n"
        "  --speed <float>            Default Reverb speed (default: 1.04)\n"
        "  --seed <int>               Default Reverb sampler seed (default: 42; 0 = rotate per utterance)\n"
        "  --no-fx                    Disable StudioFxChain by default\n"
        "  --audio-filter-model <gguf> Native C++20 denoiser (auto-detects Ceva-IP DPDFNet 0-VRAM CPU or Inworld Voice Isolator)\n"
        "  --audio-filter-cmd <cmd>   Optional legacy subprocess 16kHz PCM denoiser/isolator worker command\n"
        "  --audio-filter-blend <f>   STFT phase-preserving blend strength 0..1 (default: 0.35)\n"
        "  --audio-filter-attn-limit-db <dB> Optional DPDFNet attenuation limit in dB (e.g. 12.0; overrides blend if >= 0)\n"
        "  --audio-filter-natural            Enable zero-metallic Gauss-Markov + MMSE-recovery post-filter on DPDFNet\n"
        "  --audio-filter-floor-db <dB>      Pink room-air floor dB for --audio-filter-natural (default: -50.0)\n"
        "  --audio-filter-adaptive    SNR-adaptive DPDFNet8 STT denoising (bypass clean >=15dB, 6dB moderate, 12dB+AGC harsh <5dB)\n"
        "  --stt-beam-size <int>      Moonshine prefix-shared Tree-KV beam size 1..6 (default: 1 = greedy)\n"
        "  --stt-hotwords <csv>       Comma-separated dynamic domain hotwords for Moonshine shallow-fusion biasing\n"
        "  --stt-hotwords-file <path> Dynamic hotwords file (auto-reloaded on mtime change; 0 hardcoded words)\n"
        "  --stt-hotword-boost <f>    Per-token shallow-fusion boost in nats (default: 2.2, refunded on prefix abort)\n"
        "  --transcript-rules <json>  Optional post-STT regex replacement & pass-keyword rules JSON\n"
        "  --chatter-gate-model <gguf> Optional native C++20 Sidechat GGUF chatter gate (zero Python!)\n"
        "  --chatter-agent-name <s>   Assistant name for Sidechat context (default: Assistant)\n"
        "  --chatter-agent-aliases <s> Comma-separated aliases for Sidechat context\n"
        "  --chatter-agent-role <s>   Short role description for Sidechat context\n"
        "  --chatter-gate-cmd <cmd>   Optional fail-open JSONL post-STT chatter gate worker command\n"
        "  --chatter-drop-below <f>   Chatter gate respond threshold (default: 0.15)\n"
        "  --chatter-open-below <f>   Chatter gate open threshold (default: 0.15)\n"
        "  --wake-events <jsonl>      Optional wake-word events JSONL for strong-wake bypass\n"
        "  --profile <name>           Turnkey hardware-agnostic preset: smart-home | dictation | voice-chat | studio-denoise\n"
        "  --models-dir <dir>         Model directory for --profile auto-discovery (default: $LLAMA_VOICE_MODELS_DIR or models)\n"
        "  --stt-no-align             Skip loading 10 ms word-alignment head weights (saves VRAM when timestamps unused)\n"
        "  --realtime-lead-ms <ms>    Audio-paced TTS clause lead buffer for /v1/realtime (default: 1200; 0 = unpaced)\n"
        "  --idle-sleep-s <sec>       Unload GPU weights after N idle seconds (default: 0 = off)\n"
        "  --cpu                      Force CPU backend\n"
        "  --device <int>             Vulkan GPU device index (default: 0)\n"
        "  --threads <int>            CPU threads (default: auto-detected from CPU cores, capped at 8)\n"
        "  --stt-cpu                  Pin STT model strictly to CPU (0 MiB VRAM, zero GPU contention)\n"
        "  --speaker-id-cpu           Pin WeSpeaker Speaker ID strictly to CPU (0 MiB VRAM)\n"
        "  --aux-cpu                  Pin all auxiliary neural engines (Srota-Turn, Diarizer, Speaker-ID) strictly to CPU (0 MiB VRAM)\n"
        "  --tts-cpu                  Pin Kokoro / Reverb TTS strictly to CPU (0 MiB VRAM)\n"
        "  --cpu-affinity <spec>      Pin process/worker threads to CPU cores on Linux (e.g. 4-7 or 8-15)\n"
        "  --wake-prewarm-url <url>   Non-blocking llama.cpp URL to pre-warm on wake detection (e.g. http://127.0.0.1:8080)\n"
        "  --wake-prewarm-cooldown-s <int> Minimum seconds between wake pre-warm checks (default: 15)\n"
        "  --restorer <gguf>          Engine #15 LavaSR v2 48 kHz neural speech restorer GGUF\n"
        "  --overtone <gguf>          Engine #22 Overtone 48 kHz stereo/mono bandwidth extender & codec restorer GGUF (lazy GPU by default)\n"
        "  --hot-overtone             Keep Engine #22 Overtone preloaded at startup instead of lazy-loading on first call\n"
        "  --overtone-cpu             Pin Engine #22 Overtone strictly to CPU (0 MiB VRAM)\n"
        "  --overtone-pause-gate      Suppress >8 kHz synthesis in silent pauses (for noisy/vintage clips)\n"
        "  --tts-overtone [gguf]      Finish HTTP /v1/audio/speech TTS output to 48 kHz via Overtone (0.999+ actor identity lock)\n"
        "  --ap-bwe <gguf>            Engine #23 MIT AP-BWE 48 kHz speech bandwidth extender GGUF (33.8 MiB Q8_0, lazy GPU by default)\n"
        "  --hot-ap-bwe               Keep Engine #23 AP-BWE preloaded at startup instead of lazy-loading on first call\n"
        "  --ap-bwe-cpu               Pin Engine #23 AP-BWE strictly to CPU (0 MiB VRAM)\n"
        "  --ap-bwe-pause-gate        Suppress >cutoff synthesis during dead silent pauses (for noisy/vintage clips)\n"
        "  --tts-ap-bwe [gguf]        Finish HTTP /v1/audio/speech TTS output to 48 kHz via AP-BWE (zero-hiss amplitude+phase BWE)\n"
        "  --restorer-cpu             Pin Engine #15 speech restorer strictly to CPU (0 MiB VRAM)\n"
        "  --restorer-cutoff-hz <Hz>  FastLRMerge Linkwitz-Riley low-band preservation cutoff (default: 4000)\n"
        "  --tts-restore [gguf]       Apply Engine #15 LavaSR v2 neural studio mastering to TTS output (~12-28 ms, 0 extra scratch)\n"
        "  --tts-restore-48k          Keep true 48 kHz LavaSR v2 output on Wyoming TTS too (HTTP/MCP always keep 48 kHz when restored)\n"
        "  --lazy-reverb              Lazy-load Reverb-TTS (311 MiB VRAM) on demand while keeping shared 43 MiB HiggsDAC hot for OmniVoice\n"
        "  --tts-restore-cutoff-hz <Hz> FastLRMerge cutoff Hz for 24 kHz TTS mastering (default: 8500; preserves 100%% actor identity)\n"
        "  --omni-voices <csv|all>    Route listed cloned personas (or 'all') to 613M OmniVoice by default (keeps *_fast on Reverb)\n"
        "  --breeze-voices <csv|all>  Route listed personas (or 'all') with sibling -ref.wav to Engine #21 Breeze-TTS-2 (Dual-CFG + streaming BigVGAN)\n"
        "  --breeze-actor-auto        Auto-route utterances with inline (laugh)/(sigh)/[laugh] or [instruct:...] to Breeze-TTS-2 when loaded\n"
        "  --qwen3-actor-auto         Auto-route non-cloned [instruct:...] utterances to Qwen3-TTS-12Hz when Breeze-TTS-2 is not selected\n"
        "  --srota-turn <gguf>        Engine #16 Srota-Turn causal stereo full-duplex turn/barge-in GGUF\n"
        "  --srota-turn-cpu           Pin Engine #16 Srota-Turn strictly to CPU (0 MiB VRAM)\n"
        "  --srota-turn-stereo        Evaluate full stereo user+assistant audio (default: fast va-hint mode)\n"
        "  --diarizer <gguf>          Engine #18 Nemotron-3-Diarization 8-speaker overlapping diarizer GGUF\n"
        "  --diarizer-cpu             Pin Engine #18 Nemotron-3-Diarization strictly to CPU (0 MiB VRAM)\n"
        "  --diarizer-preset <mode>   Default /v1/audio/diarize mode: offline|streaming|low_latency (default: offline)\n"
        "  --voxlock <gguf>           Engine #19 VoxLock target-speaker voice isolation GGUF (24 ms causal, 0 MiB VRAM)\n"
        "  --voxlock-target <n=wav>   Enroll named target speaker clip for /v1/audio/isolate (repeatable)\n"
        "  --wake-voxlock [mode]      Speaker-locked VoxLock on Wyoming ASR: off|auto|always (default: off; auto adds 0 ms on clean single-speaker turns)\n"
        "  --npu-sidecar              Probe & enable opt-in AMD XDNA 2 NPU sidecar accelerator (auto CPU fallback)\n"
        "  --llm-reasoning-mode <m>   Forward reasoning mode to upstream LLM: auto|parallel|on|off|server (default: auto; parallel enables 2-slot Think-While-Talking + Verdict Guard)\n"
        "  --no-llm-bridge-ack        Disable Sophon-style sub-600 ms spoken thinking bridge on complex queries\n"
        "  --no-speculative-prefill   Disable speculative LLM KV pre-warm from stabilized partial STT\n"
        "  --stt-stream-latency <m>   Cohere AlignAtt streaming latency preset: low (0.32s) | balanced (0.64s) | accurate (1.28s)\n"
        "  --no-cohere-alignatt       Disable native Cohere AlignAtt streaming on /v1/realtime (fallback to LocalAgreement-2)\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    llama_voice::platform::init_low_footprint_allocator();
    // Enable dense Vulkan MUL_MAT_GATE_UP_SWIGLU + RMS_NORM_MUL_Q8 fusion by default before Vulkan init
    // (bit-exact -6.9% to -27.4% on Breeze-TTS-2 Dual-CFG DD & +2.1% on Cohere; override via env=0|1).
    llama_voice::platform::set_env_default("GGML_ARIFI_GATE_UP_SWIGLU", "3");
    llama_voice::platform::SocketRuntimeGuard sock_guard;
    if (!sock_guard.ok) {
        std::fprintf(stderr, "Failed to initialize platform sockets\n");
        return EXIT_FAILURE;
    }

    // Fast zero-model-load container health probe: --health-check [url] [--api-key-file <path>]
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--health-check") {
            std::string hc_url = "http://127.0.0.1:8086/health";
            std::string hc_key_file;
            for (int j = 1; j < argc; ++j) {
                const std::string_view aj(argv[j]);
                if (aj == "--health-check") {
                    if (j + 1 < argc && argv[j + 1][0] != '-') hc_url = argv[++j];
                } else if (aj == "--api-key-file" && j + 1 < argc) {
                    hc_key_file = argv[++j];
                }
            }
            std::string hc_key, hc_err;
            if (!llama_voice::load_api_key_secret(hc_key_file, hc_key, "VOICE_API_KEY", &hc_err)) {
                return EXIT_FAILURE;
            }
            return llama_voice::run_http_health_check(hc_url, hc_key);
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::string reverb_path;
    std::string dac_path;
    bool        reverb_lazy = false;
    std::string omnivoice_path;
    bool        omnivoice_lazy = true; // default lazy (0 MiB idle RAM/VRAM)
    bool        omnivoice_prefer_fr = true; // route French to OmniVoice (Metropolitan France French) when loaded
    std::string kale_path;
    std::string kokoro_path;
    bool        kokoro_lazy = false;
    std::string qwen3_tts_path;
    std::string qwen3_dec_path;
    bool        qwen3_tts_lazy      = true;
    bool        qwen3_tts_force_cpu = false;
    std::string breeze_tts_path;
    std::string breeze_dec_path;
    std::string breeze_enc_path;
    bool        breeze_tts_lazy      = true;
    bool        breeze_tts_force_cpu = false;
    std::string breeze_voices_spec;
    bool        breeze_actor_auto    = false;
    bool        qwen3_actor_auto     = false;
    int         lazy_idle_s = 300;
    std::string stt_path;
    std::string lazy_whisper_stt_path;
    std::string stt_lang      = "en";
    bool        stt_translate = false;
    std::string omni_path;
    std::string wake_path;
    llama_voice::WakeWordConfig wake_cfg;
    std::string wake_flag_file;
    std::string wake_log_dir;
    bool        wake_denoise       = false;
    std::string wake_denoise_model;
    int         wake_preroll_ms    = 0;
    std::string voice_context_file;
    bool        aec_enabled        = false;
    llama_voice::dsp::AecConfig aec_cfg;
    bool        beamform_enabled   = false;
    llama_voice::dsp::BeamformerConfig beamform_cfg;
    bool        dereverb_enabled   = false;
    llama_voice::dsp::DereverbConfig dereverb_cfg;
    if (const char * ev_dr = std::getenv("GGML_ARIFI_DEREVERB"); ev_dr && ev_dr[0] == '1') {
        dereverb_enabled = true;
    }
    bool        wake_verify        = false;
    bool        wake_verify_strong = false;
    float       wake_strong_thresh = 0.62f;
    float       wake_owner_min_cos       = 0.36f;
    float       wake_block_min_cos       = 0.48f;
    float       wake_nearmiss_min_logprob = -0.55f;
    float       wake_followup_s          = 0.0f;
    bool        wake_vad_spotter         = false;
    bool        wake_llr                 = true;
    float       wake_vad_min_logprob     = -0.68f;
    float       wake_vad_cooldown_s      = 2.0f;
    std::vector<std::string> wake_custom_phrases;
    std::vector<std::string> wake_block_speakers;
    std::string wake_playback_flag_file;
    float       wake_playback_floor = 0.60f;
    std::string speaker_id_path;
    std::string speaker_dir;
    std::string speaker_memory_dir;
    bool        speaker_tag_transcript = false;
    bool        speaker_auto_adapt     = false;
    bool        speaker_auto_guest     = false;
    std::string vad_path;
    float       vad_threshold          = 0.45f;
    bool        wyoming_server_vad           = true;
    int         wyoming_vad_silence_ms       = 800;
    float       wyoming_vad_timeout_s        = 15.0f;
    bool        wyoming_smart_eos            = true;
    int         wyoming_smart_eos_ms         = 420;
    int         wyoming_smart_eos_dangling_ms = 1100;
    if (const char * ev_svad = std::getenv("GGML_ARIFI_WYOMING_SERVER_VAD"); ev_svad && ev_svad[0] == '0') {
        wyoming_server_vad = false;
    }
    if (const char * ev_seos = std::getenv("GGML_ARIFI_WYOMING_SMART_EOS"); ev_seos && ev_seos[0] == '0') {
        wyoming_smart_eos = false;
    }
    std::vector<std::pair<std::string, std::string>> speaker_refs;
    std::vector<std::string> voice_specs;
    std::string voices_dir;
    std::string cues_dir;
    std::string clone_encoder_path;
    std::string default_voice_arg;
    std::string kale_default_voice_arg;
    std::string http_host    = "127.0.0.1";
    int         http_port    = 18208;
    std::string api_key_file;
    std::string server_alias = "llama-voice";
    std::string wyoming_host = "127.0.0.1";
    int         wyoming_port = 18207;
    bool        wyoming_port_set = false;
    std::vector<WyomingBindSpec> wyoming_binds;

    llama_voice::ReverbLoadOptions lopts;
    {
        // Hardware-agnostic default CPU thread count (avoids oversubscription on 4-core N100/Pi or 32-thread desktops)
        const unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0)      lopts.cpu_threads = 4;
        else if (hc <= 4) lopts.cpu_threads = static_cast<int>(hc);
        else              lopts.cpu_threads = static_cast<int>(std::clamp<unsigned>(hc / 2u, 4u, 8u));
    }
    std::string                    profile_name;
    std::string                    models_dir_arg = "models";
    if (const char * ev_md = std::getenv("LLAMA_VOICE_MODELS_DIR"); ev_md && ev_md[0] != '\0') {
        models_dir_arg = ev_md;
    }
    llama_voice::SynthesisOptions  def_sopts;
    int                            idle_sleep_s = 0;
    int                            gpu_keepalive_cli = -1; // -1 = auto, 0 = off, 1 = on
    std::string                    audio_filter_model;
    std::string                    audio_filter_cmd;
    float                          audio_filter_blend = 0.35f;
    float                          audio_filter_attn_limit_db = -1.0f;
    llama_voice::DpdfNetNaturalOptions audio_filter_natural;
    bool                           audio_filter_adaptive = false;
    llama_voice::MoonshineDecodeOptions stt_decode_opts;
    std::vector<std::pair<std::string, float>> stt_hotwords;
    std::string                    stt_hotwords_file;
    std::string                    pronunciations_file;
    bool                           stt_clean_mode      = false;
    bool                           stt_word_timestamps = false;
    bool                           stt_load_align      = true;
    int                            realtime_lead_ms    = 1200;
    std::string                    transcript_rules_path;
    std::string                    chatter_gate_model;
    llama_voice::SidechatAgent     chatter_agent;
    std::string                    chatter_gate_cmd;
    float                          chatter_drop_below = 0.15f;
    float                          chatter_open_below = 0.15f;
    std::string                    wake_events_path;
    std::string                    wake_prewarm_url;
    int                            wake_prewarm_cooldown_s = 15;
    bool                           stt_force_cpu        = false;
    bool                           speaker_id_force_cpu = false;
    bool                           tts_force_cpu        = false;
    std::string                    restorer_path;
    bool                           restorer_force_cpu   = false;
    float                          restorer_cutoff_hz     = 4000.0f;
    float                          tts_restorer_cutoff_hz = 8500.0f;
    bool                           tts_restore_enabled    = false;
    bool                           tts_restore_48k        = false;
    std::string                    overtone_path;
    bool                           overtone_lazy          = true;
    bool                           overtone_force_cpu     = false;
    bool                           overtone_pause_gate    = false;
    bool                           tts_overtone_enabled   = false;
    std::string                    ap_bwe_path;
    bool                           ap_bwe_lazy            = true;
    bool                           ap_bwe_force_cpu       = false;
    bool                           ap_bwe_pause_gate      = false;
    bool                           tts_ap_bwe_enabled     = false;
    std::string                    omni_voices_spec;
    std::string                    srota_turn_path;
    bool                           srota_turn_force_cpu = false;
    bool                           srota_turn_va_hint   = true;
    std::string                    diarizer_path;
    bool                           diarizer_force_cpu   = false;
    std::string                    diarizer_preset      = "offline";
    std::string                    voxlock_path;
    std::string                    wake_voxlock_mode    = "off";
    std::vector<std::pair<std::string, std::string>> voxlock_targets;
    bool                           npu_sidecar_enable   = false;
    bool                           llm_bridge_ack       = true;
    bool                           speculative_prefill  = true;
    bool                           cohere_alignatt      = true;
    llama_voice::CohereAsrStreamLatency stt_stream_latency = llama_voice::CohereAsrStreamLatency::Balanced;
    std::string                    cpu_affinity_spec;
    llama_voice::LlmStreamConfig   llm_cfg;

    // Pass 0: scan for --profile / --models-dir so turnkey presets populate defaults BEFORE
    // explicit CLI flags (any user-provided flag cleanly overrides the profile!).
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--profile" && i + 1 < argc) profile_name = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) models_dir_arg = argv[++i];
    }
    if (!profile_name.empty()) {
        const std::filesystem::path mdir(models_dir_arg);
        auto pick_first = [&](std::initializer_list<const char *> names) -> std::string {
            for (const char * nm : names) {
                const auto p = mdir / nm;
                if (std::filesystem::exists(p)) return p.string();
            }
            return {};
        };
        if (profile_name == "smart-home" || profile_name == "smart-home-cpu") {
            if (profile_name == "smart-home-cpu") lopts.use_vulkan = false;
            stt_path = (profile_name == "smart-home-cpu")
                ? pick_first({"cohere-transcribe-2.0-nano-q4_k.gguf", "cohere-transcribe-2.0-nano-q5_0.gguf", "whisper-tiny-q5_0.gguf"})
                : pick_first({"cohere-transcribe-2.0-nano-q5_0.gguf", "cohere-transcribe-2.0-nano-q4_k.gguf", "whisper-tiny-q5_0.gguf"});
            kale_path          = pick_first({"kale-nano.gguf"});
            kokoro_path        = pick_first({"kokoro-82m-f16.gguf"});
            kokoro_lazy        = !kokoro_path.empty(); // 0 MB idle RAM/VRAM for 54 voices until first spoken reply
            vad_path           = pick_first({"silero-vad-v5.gguf"});
            wake_path          = pick_first({"openwakeword.gguf"});
            speaker_id_path    = pick_first({"wespeaker-resnet34-f16.gguf"});
            audio_filter_model = pick_first({"dpdfnet8-q8_0.gguf", "dpdfnet2-q8_0.gguf", "dpdfnet-baseline-q8_0.gguf"});
            audio_filter_adaptive        = !audio_filter_model.empty();
            audio_filter_natural.enabled = !audio_filter_model.empty();
            aec_enabled                  = true;
            aec_cfg.post_filter          = true;
            stt_load_align = false; // word timestamps rarely needed for HA smart-home; saves GPU VRAM
            if (profile_name == "smart-home") idle_sleep_s = 300;
            if (!wake_path.empty()) {
                wake_cfg.threshold               = 0.27f;
                wake_cfg.filtered_threshold      = 0.40f;
                wake_cfg.dpdfnet_threshold       = 0.38f;
                wake_cfg.nearmiss_threshold      = 0.12f;
                wake_cfg.dpdfnet_mmse_pre        = true;
                wake_denoise                     = !audio_filter_model.empty();
                wake_denoise_model               = audio_filter_model;
                wake_verify                      = true;
                wake_verify_strong               = true;
                wake_strong_thresh               = 0.62f;
                wake_nearmiss_min_logprob        = -0.60f;
                wake_vad_spotter                 = !vad_path.empty();
            }
            wyoming_server_vad = !vad_path.empty();
            wyoming_smart_eos  = !vad_path.empty();
        } else if (profile_name == "dictation") {
            stt_path = pick_first({"cohere-transcribe-2.0-q5_0.gguf", "cohere-transcribe-2.0-nano-q5_0.gguf",
                                   "cohere-transcribe-2.0-nano-q4_k.gguf", "whisper-tiny-q5_0.gguf"});
            audio_filter_model = pick_first({"dpdfnet8-48khz-hr-q8_0.gguf", "dpdfnet2-48khz-hr-q8_0.gguf", "dpdfnet8-q8_0.gguf"});
            audio_filter_natural.enabled = !audio_filter_model.empty();
            stt_decode_opts.beam_size    = 3;
            stt_clean_mode               = true;
            stt_word_timestamps          = true;
            stt_load_align               = true;
            wyoming_port                 = 0;
        } else if (profile_name == "voice-chat") {
            stt_path           = pick_first({"cohere-transcribe-2.0-nano-q5_0.gguf", "cohere-transcribe-2.0-nano-q4_k.gguf", "whisper-tiny-q5_0.gguf"});
            kokoro_path        = pick_first({"kokoro-82m-f16.gguf"});
            vad_path           = pick_first({"silero-vad-v5.gguf"});
            audio_filter_model = pick_first({"dpdfnet8-q8_0.gguf", "dpdfnet2-q8_0.gguf"});
            audio_filter_natural.enabled = !audio_filter_model.empty();
            stt_load_align               = false;
            realtime_lead_ms             = 1200;
            wyoming_port                 = 0;
        } else if (profile_name == "studio-denoise") {
            audio_filter_model = pick_first({"dpdfnet8-48khz-hr-q8_0.gguf", "dpdfnet2-48khz-hr-q8_0.gguf",
                                             "dpdfnet8-q8_0.gguf", "dpdfnet2-q8_0.gguf"});
            audio_filter_natural.enabled = true;
            wyoming_port                 = 0;
        } else {
            std::fprintf(stderr, "Unknown --profile: %s (expected smart-home, smart-home-cpu, dictation, voice-chat, or studio-denoise)\n",
                         profile_name.c_str());
            return EXIT_FAILURE;
        }
        std::fprintf(stderr, "[Server] Applied --profile %s (models-dir=%s, threads=%d)\n",
                     profile_name.c_str(), models_dir_arg.c_str(), lopts.cpu_threads);
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        bool handled = true;
        if (a == "--profile" && i + 1 < argc) { ++i; continue; }
        else if (a == "--models-dir" && i + 1 < argc) { ++i; continue; }
        else if (a == "--reverb" && i + 1 < argc) reverb_path = argv[++i];
        else if (a == "--lazy-reverb") reverb_lazy = true;
        else if (a == "--dac" && i + 1 < argc) dac_path = argv[++i];
        else if (a == "--omnivoice" && i + 1 < argc) omnivoice_path = argv[++i];
        else if (a == "--lazy-omnivoice") omnivoice_lazy = true;
        else if (a == "--hot-omnivoice") omnivoice_lazy = false;
        else if (a == "--reverb-french") omnivoice_prefer_fr = false;
        else if (a == "--kale" && i + 1 < argc) kale_path = argv[++i];
        else if (a == "--kokoro" && i + 1 < argc) kokoro_path = argv[++i];
        else if (a == "--lazy-kokoro") kokoro_lazy = true;
        else if (a == "--qwen3-tts" && i + 1 < argc) qwen3_tts_path = argv[++i];
        else if (a == "--qwen3-dec" && i + 1 < argc) qwen3_dec_path = argv[++i];
        else if (a == "--lazy-qwen3-tts") qwen3_tts_lazy = true;
        else if (a == "--hot-qwen3-tts") qwen3_tts_lazy = false;
        else if (a == "--qwen3-tts-cpu") qwen3_tts_force_cpu = true;
        else if (a == "--breeze-tts" && i + 1 < argc) breeze_tts_path = argv[++i];
        else if (a == "--breeze-dec" && i + 1 < argc) breeze_dec_path = argv[++i];
        else if (a == "--breeze-enc" && i + 1 < argc) breeze_enc_path = argv[++i];
        else if (a == "--lazy-breeze-tts") breeze_tts_lazy = true;
        else if (a == "--hot-breeze-tts") breeze_tts_lazy = false;
        else if (a == "--breeze-tts-cpu") breeze_tts_force_cpu = true;
        else if (a == "--lazy-idle-s" && i + 1 < argc) lazy_idle_s = std::max(0, std::atoi(argv[++i]));
        else if ((a == "--stt" || a == "--whisper") && i + 1 < argc) stt_path = argv[++i];
        else if (a == "--lazy-whisper-stt" && i + 1 < argc) lazy_whisper_stt_path = argv[++i];
        else if (a == "--stt-lang" && i + 1 < argc) stt_lang = argv[++i];
        else if (a == "--stt-translate") stt_translate = true;
        else if (a == "--omni" && i + 1 < argc) omni_path = argv[++i];
        else if (a == "--speaker-id" && i + 1 < argc) speaker_id_path = argv[++i];
        else if (a == "--speaker-dir" && i + 1 < argc) speaker_dir = argv[++i];
        else if (a == "--speaker-memory-dir" && i + 1 < argc) speaker_memory_dir = argv[++i];
        else if (a == "--speaker-auto-adapt") speaker_auto_adapt = true;
        else if (a == "--speaker-auto-guest") speaker_auto_guest = true;
        else if (a == "--speaker-tag-transcript") speaker_tag_transcript = true;
        else if (a == "--vad" && i + 1 < argc) vad_path = argv[++i];
        else if (a == "--vad-threshold" && i + 1 < argc) vad_threshold = std::strtof(argv[++i], nullptr);
        else if (a == "--no-wyoming-server-vad") wyoming_server_vad = false;
        else if (a == "--wyoming-vad-silence-ms" && i + 1 < argc) wyoming_vad_silence_ms = std::clamp(std::atoi(argv[++i]), 200, 5000);
        else if (a == "--wyoming-vad-timeout-s" && i + 1 < argc) wyoming_vad_timeout_s = std::clamp(std::strtof(argv[++i], nullptr), 3.0f, 60.0f);
        else if (a == "--no-wyoming-smart-eos") wyoming_smart_eos = false;
        else if (a == "--wyoming-smart-eos-ms" && i + 1 < argc) wyoming_smart_eos_ms = std::clamp(std::atoi(argv[++i]), 192, 1500);
        else if (a == "--wyoming-smart-eos-dangling-ms" && i + 1 < argc) wyoming_smart_eos_dangling_ms = std::clamp(std::atoi(argv[++i]), 500, 3000);
        else if (a == "--speaker" && i + 1 < argc) {
            std::string kv = argv[++i];
            auto eq = kv.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < kv.size()) {
                speaker_refs.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            }
        }
        else if (a == "--wake" && i + 1 < argc) wake_path = argv[++i];
        else if (a == "--wake-threshold" && i + 1 < argc) wake_cfg.threshold = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-filtered-threshold" && i + 1 < argc) wake_cfg.filtered_threshold = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-trigger-level" && i + 1 < argc) wake_cfg.trigger_level = std::max(1, std::atoi(argv[++i]));
        else if (a == "--wake-refractory-s" && i + 1 < argc) wake_cfg.refractory_seconds = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-flag-file" && i + 1 < argc) wake_flag_file = argv[++i];
        else if (a == "--wake-playback-flag-file" && i + 1 < argc) wake_playback_flag_file = argv[++i];
        else if (a == "--wake-playback-floor" && i + 1 < argc) wake_playback_floor = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-verify") wake_verify = true;
        else if (a == "--wake-verify-strong") { wake_verify_strong = true; wake_verify = true; }
        else if (a == "--wake-strong-threshold" && i + 1 < argc) wake_strong_thresh = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-owner-min-cos" && i + 1 < argc) wake_owner_min_cos = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-block-speaker" && i + 1 < argc) wake_block_speakers.push_back(argv[++i]);
        else if (a == "--wake-block-min-cos" && i + 1 < argc) wake_block_min_cos = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-log-dir" && i + 1 < argc) wake_log_dir = argv[++i];
        else if (a == "--wake-denoise") wake_denoise = true;
        else if (a == "--wake-denoise-model" && i + 1 < argc) { wake_denoise_model = argv[++i]; wake_denoise = true; }
        else if (a == "--wake-denoise-threshold" && i + 1 < argc) wake_cfg.dpdfnet_threshold = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-denoise-blend" && i + 1 < argc) wake_cfg.dpdfnet_blend = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 1.0f);
        else if (a == "--no-wake-agc") wake_cfg.dpdfnet_agc = false;
        else if (a == "--wake-agc-max-gain-db" && i + 1 < argc) wake_cfg.dpdfnet_agc_max_gain_db = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 24.0f);
        else if (a == "--wake-mmse-pre") wake_cfg.dpdfnet_mmse_pre = true;
        else if (a == "--no-wake-mmse-pre") wake_cfg.dpdfnet_mmse_pre = false;
        else if (a == "--mmse-max-atten-db" && i + 1 < argc) wake_cfg.dpdfnet_mmse_max_atten_db = std::clamp(std::strtof(argv[++i], nullptr), -30.0f, 0.0f);
        else if (a == "--no-wake-llr") wake_llr = false;
        else if (a == "--wake-nearmiss-threshold" && i + 1 < argc) wake_cfg.nearmiss_threshold = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 0.95f);
        else if (a == "--wake-nearmiss-min-logprob" && i + 1 < argc) wake_nearmiss_min_logprob = std::clamp(std::strtof(argv[++i], nullptr), -2.5f, 0.0f);
        else if (a == "--wake-nearmiss-cooldown-s" && i + 1 < argc) wake_cfg.nearmiss_cooldown_s = std::clamp(std::strtof(argv[++i], nullptr), 0.2f, 10.0f);
        else if (a == "--wake-followup-s" && i + 1 < argc) wake_followup_s = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 20.0f);
        else if (a == "--wake-vad-spotter") wake_vad_spotter = true;
        else if (a == "--wake-vad-min-logprob" && i + 1 < argc) wake_vad_min_logprob = std::clamp(std::strtof(argv[++i], nullptr), -2.5f, 0.0f);
        else if (a == "--wake-vad-cooldown-s" && i + 1 < argc) wake_vad_cooldown_s = std::clamp(std::strtof(argv[++i], nullptr), 0.5f, 15.0f);
        else if (a == "--wake-phrases" && i + 1 < argc) {
            wake_vad_spotter = true;
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                const std::string np = normalize_wake_phrase(item);
                if (np.size() >= 4) wake_custom_phrases.push_back(np);
            }
        }
        else if (a == "--wake-keep-room-filter") wake_cfg.keep_room_filter_with_dpdfnet = true;
        else if (a == "--wake-preroll-ms" && i + 1 < argc) wake_preroll_ms = std::clamp(std::atoi(argv[++i]), 0, 2000);
        else if (a == "--voice-context-file" && i + 1 < argc) voice_context_file = argv[++i];
        else handled = false;
        if (handled) continue;

        handled = true;
        if (a == "--aec") aec_enabled = true;
        else if (a == "--aec-tail-ms" && i + 1 < argc) { aec_cfg.tail_ms = std::clamp(std::atoi(argv[++i]), 32, 480); aec_enabled = true; }
        else if (a == "--aec-delay-ms" && i + 1 < argc) { aec_cfg.delay_ms = std::clamp(std::atoi(argv[++i]), 0, 1000); aec_cfg.auto_delay = (aec_cfg.delay_ms == 0); aec_enabled = true; }
        else if (a == "--aec-res") { aec_cfg.post_filter = true; aec_enabled = true; }
        else if (a == "--beamform") beamform_enabled = true;
        else if (a == "--beamform-angle" && i + 1 < argc) { beamform_cfg.target_angle_deg = std::strtof(argv[++i], nullptr); beamform_enabled = true; }
        else if (a == "--beamform-spacing-mm" && i + 1 < argc) { beamform_cfg.mic_spacing_m = std::clamp(std::strtof(argv[++i], nullptr) / 1000.0f, 0.01f, 1.0f); beamform_enabled = true; }
        else if (a == "--beamform-circular") { beamform_cfg.circular = true; beamform_enabled = true; }
        else if (a == "--dereverb") dereverb_enabled = true;
        else if (a == "--dereverb-strength" && i + 1 < argc) { dereverb_cfg.strength = std::clamp(std::strtof(argv[++i], nullptr), 0.0f, 1.0f); dereverb_enabled = true; }
        else if (a == "--dereverb-rt60" && i + 1 < argc) { dereverb_cfg.estimated_rt60_s = std::clamp(std::strtof(argv[++i], nullptr), 0.15f, 2.0f); dereverb_enabled = true; }
        else if (a == "--no-wake-room-filter") wake_cfg.enable_room_filter = false;
        else if (a == "--voice" && i + 1 < argc) voice_specs.push_back(argv[++i]);
        else if (a == "--voices-dir" && i + 1 < argc) voices_dir = argv[++i];
        else if (a == "--cues-dir" && i + 1 < argc) cues_dir = argv[++i];
        else if (a == "--clone-encoder" && i + 1 < argc) clone_encoder_path = argv[++i];
        else if (a == "--default-voice" && i + 1 < argc) default_voice_arg = argv[++i];
        else if (a == "--kale-default-voice" && i + 1 < argc) kale_default_voice_arg = argv[++i];
        else if ((a == "--http-host" || a == "--host") && i + 1 < argc) http_host = argv[++i];
        else if ((a == "--http-port" || a == "--port") && i + 1 < argc) http_port = std::atoi(argv[++i]);
        else if (a == "--api-key-file" && i + 1 < argc) api_key_file = argv[++i];
        else if (a == "--alias" && i + 1 < argc) server_alias = argv[++i];
        else if (a == "--wyoming-host" && i + 1 < argc) wyoming_host = argv[++i];
        else if (a == "--wyoming-port" && i + 1 < argc) { wyoming_port = std::atoi(argv[++i]); wyoming_port_set = true; }
        else if (a == "--wyoming-bind" && i + 1 < argc) {
            WyomingBindSpec bs;
            if (!parse_wyoming_bind(argv[++i], bs)) {
                std::fprintf(stderr, "Invalid --wyoming-bind spec (expected role=host:port): %s\n", argv[i]);
                return EXIT_FAILURE;
            }
            wyoming_binds.push_back(std::move(bs));
        }
        else if (a == "--steps" && i + 1 < argc) def_sopts.sampler.steps = std::atoi(argv[++i]);
        else if (a == "--speed" && i + 1 < argc) def_sopts.sampler.speed = std::strtof(argv[++i], nullptr);
        else if (a == "--seed" && i + 1 < argc) def_sopts.sampler.seed = std::atoi(argv[++i]);
        else if (a == "--no-fx") def_sopts.studio_fx = false;
        else if (a == "--audio-filter-model" && i + 1 < argc) audio_filter_model = argv[++i];
        else if (a == "--audio-filter-cmd" && i + 1 < argc) audio_filter_cmd = argv[++i];
        else if (a == "--audio-filter-blend" && i + 1 < argc) audio_filter_blend = std::strtof(argv[++i], nullptr);
        else if (a == "--audio-filter-attn-limit-db" && i + 1 < argc) audio_filter_attn_limit_db = std::strtof(argv[++i], nullptr);
        else if (a == "--audio-filter-natural") audio_filter_natural.enabled = true;
        else if (a == "--audio-filter-floor-db" && i + 1 < argc) {
            audio_filter_natural.enabled = true;
            audio_filter_natural.comfort_floor_db = std::strtof(argv[++i], nullptr);
        }
        else if (a == "--audio-filter-adaptive") audio_filter_adaptive = true;
        else handled = false;
        if (handled) continue;

        handled = true;
        if (a == "--stt-beam-size" && i + 1 < argc) stt_decode_opts.beam_size = std::atoi(argv[++i]);
        else if (a == "--stt-hotword-boost" && i + 1 < argc) stt_decode_opts.hotword_boost = std::strtof(argv[++i], nullptr);
        else if (a == "--stt-hotwords" && i + 1 < argc) ServerState::parse_hotwords_text(argv[++i], stt_hotwords);
        else if (a == "--stt-hotwords-file" && i + 1 < argc) stt_hotwords_file = argv[++i];
        else if (a == "--pronunciations-file" && i + 1 < argc) pronunciations_file = argv[++i];
        else if (a == "--stt-clean") stt_clean_mode = true;
        else if (a == "--stt-word-timestamps") stt_word_timestamps = true;
        else if (a == "--stt-no-align") stt_load_align = false;
        else if (a == "--realtime-lead-ms" && i + 1 < argc) realtime_lead_ms = std::clamp(std::atoi(argv[++i]), 0, 10000);
        else if (a == "--transcript-rules" && i + 1 < argc) transcript_rules_path = argv[++i];
        else if (a == "--chatter-gate-model" && i + 1 < argc) chatter_gate_model = argv[++i];
        else if (a == "--chatter-agent-name" && i + 1 < argc) chatter_agent.name = argv[++i];
        else if (a == "--chatter-agent-aliases" && i + 1 < argc) {
            chatter_agent.aliases.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                size_t b = 0, e = item.size();
                while (b < e && std::isspace(static_cast<unsigned char>(item[b]))) ++b;
                while (e > b && std::isspace(static_cast<unsigned char>(item[e - 1]))) --e;
                if (e > b) chatter_agent.aliases.push_back(item.substr(b, e - b));
            }
        }
        else if (a == "--chatter-agent-role" && i + 1 < argc) chatter_agent.role = argv[++i];
        else if (a == "--chatter-gate-cmd" && i + 1 < argc) chatter_gate_cmd = argv[++i];
        else if (a == "--chatter-drop-below" && i + 1 < argc) chatter_drop_below = std::strtof(argv[++i], nullptr);
        else if (a == "--chatter-open-below" && i + 1 < argc) chatter_open_below = std::strtof(argv[++i], nullptr);
        else if (a == "--wake-events" && i + 1 < argc) wake_events_path = argv[++i];
        else if (a == "--llm-url" && i + 1 < argc) llm_cfg.base_url = argv[++i];
        else if (a == "--llm-model" && i + 1 < argc) llm_cfg.model = argv[++i];
        else if (a == "--llm-api-key" && i + 1 < argc) llm_cfg.api_key = argv[++i];
        else if (a == "--llm-system" && i + 1 < argc) llm_cfg.system_prompt = argv[++i];
        else if (a == "--idle-sleep-s" && i + 1 < argc) idle_sleep_s = std::atoi(argv[++i]);
        else if (a == "--cpu") lopts.use_vulkan = false;
        else if (a == "--stt-cpu") stt_force_cpu = true;
        else if (a == "--speaker-id-cpu") speaker_id_force_cpu = true;
        else if (a == "--aux-cpu") {
            speaker_id_force_cpu = true;
            srota_turn_force_cpu = true;
            diarizer_force_cpu   = true;
        }
        else if (a == "--tts-cpu") tts_force_cpu = true;
        else if (a == "--cpu-affinity" && i + 1 < argc) cpu_affinity_spec = argv[++i];
        else if (a == "--wake-prewarm-url" && i + 1 < argc) wake_prewarm_url = argv[++i];
        else if (a == "--wake-prewarm-cooldown-s" && i + 1 < argc) wake_prewarm_cooldown_s = std::clamp(std::atoi(argv[++i]), 1, 3600);
        else if (a == "--gpu-keepalive") gpu_keepalive_cli = 1;
        else if (a == "--no-gpu-keepalive") gpu_keepalive_cli = 0;
        else if (a == "--device" && i + 1 < argc) lopts.gpu_device = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) lopts.cpu_threads = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return EXIT_SUCCESS; }
        else { handled = false; }

        if (!handled) {
            handled = true;
            if (a == "--restorer" && i + 1 < argc) restorer_path = argv[++i];
            else if (a == "--restorer-cpu") restorer_force_cpu = true;
            else if (a == "--restorer-cutoff-hz" && i + 1 < argc) restorer_cutoff_hz = std::strtof(argv[++i], nullptr);
            else if (a == "--tts-restore") {
                tts_restore_enabled = true;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    restorer_path = argv[++i];
                }
            }
            else if (a == "--tts-restore-48k") tts_restore_48k = true;
            else if (a == "--tts-restore-cutoff-hz" && i + 1 < argc) tts_restorer_cutoff_hz = std::strtof(argv[++i], nullptr);
            else if (a == "--overtone" && i + 1 < argc) overtone_path = argv[++i];
            else if (a == "--hot-overtone") overtone_lazy = false;
            else if (a == "--overtone-cpu") overtone_force_cpu = true;
            else if (a == "--overtone-pause-gate") overtone_pause_gate = true;
            else if (a == "--tts-overtone") {
                tts_overtone_enabled = true;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    overtone_path = argv[++i];
                }
            }
            else if (a == "--ap-bwe" && i + 1 < argc) ap_bwe_path = argv[++i];
            else if (a == "--hot-ap-bwe") ap_bwe_lazy = false;
            else if (a == "--ap-bwe-cpu") ap_bwe_force_cpu = true;
            else if (a == "--ap-bwe-pause-gate") ap_bwe_pause_gate = true;
            else if (a == "--tts-ap-bwe") {
                tts_ap_bwe_enabled = true;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    ap_bwe_path = argv[++i];
                }
            }
            else if (a == "--omni-voices" && i + 1 < argc) omni_voices_spec = argv[++i];
            else if (a == "--breeze-voices" && i + 1 < argc) breeze_voices_spec = argv[++i];
            else if (a == "--breeze-actor-auto") breeze_actor_auto = true;
            else if (a == "--qwen3-actor-auto") qwen3_actor_auto = true;
            else if (a == "--srota-turn" && i + 1 < argc) srota_turn_path = argv[++i];
            else if (a == "--srota-turn-cpu") srota_turn_force_cpu = true;
            else if (a == "--srota-turn-stereo") srota_turn_va_hint = false;
            else if (a == "--diarizer" && i + 1 < argc) diarizer_path = argv[++i];
            else if (a == "--diarizer-cpu") diarizer_force_cpu = true;
            else if (a == "--diarizer-preset" && i + 1 < argc) diarizer_preset = argv[++i];
            else if (a == "--voxlock" && i + 1 < argc) voxlock_path = argv[++i];
            else if (a == "--wake-voxlock") {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    wake_voxlock_mode = to_lower_ascii(argv[++i]);
                } else {
                    wake_voxlock_mode = "auto";
                }
                if (wake_voxlock_mode != "off" && wake_voxlock_mode != "auto" && wake_voxlock_mode != "always") {
                    std::fprintf(stderr, "Invalid --wake-voxlock '%s' (use off|auto|always)\n", wake_voxlock_mode.c_str());
                    return EXIT_FAILURE;
                }
            }
            else if (a == "--voxlock-target" && i + 1 < argc) {
                std::string kv = argv[++i];
                auto eq = kv.find('=');
                if (eq != std::string::npos && eq > 0 && eq + 1 < kv.size()) {
                    voxlock_targets.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
                }
            }
            else if (a == "--npu-sidecar") npu_sidecar_enable = true;
            else if (a == "--llm-reasoning-mode" && i + 1 < argc) llm_cfg.reasoning_mode = argv[++i];
            else if (a == "--no-llm-bridge-ack") llm_bridge_ack = false;
            else if (a == "--no-speculative-prefill") speculative_prefill = false;
            else if (a == "--no-cohere-alignatt") cohere_alignatt = false;
            else if (a == "--stt-stream-latency" && i + 1 < argc) {
                const std::string val = argv[++i];
                if (!llama_voice::parse_cohere_stream_latency(val, stt_stream_latency)) {
                    std::fprintf(stderr, "Invalid --stt-stream-latency '%s' (use low|balanced|accurate)\n", val.c_str());
                    return EXIT_FAILURE;
                }
            }
            else {
                std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
                print_usage(argv[0]);
                return EXIT_FAILURE;
            }
        }
    }

    const bool want_reverb = !reverb_path.empty() && !dac_path.empty() &&
                             (!voice_specs.empty() || !voices_dir.empty() || !clone_encoder_path.empty());
    const bool want_kale   = !kale_path.empty();
    const bool want_kokoro = !kokoro_path.empty();
    if (!qwen3_tts_path.empty() && qwen3_dec_path.empty()) {
        const auto parent = std::filesystem::path(qwen3_tts_path).parent_path();
        for (const char * cand : {"qwen3-tts-decoder-12hz-f16.gguf", "qwen3-tts-decoder-12hz-q8_0.gguf", "qwen3-tts-decoder-12hz-f32.gguf"}) {
            const auto p = parent / cand;
            if (std::filesystem::exists(p)) { qwen3_dec_path = p.string(); break; }
        }
    }
    const bool want_qwen3  = !qwen3_tts_path.empty() && !qwen3_dec_path.empty();
    if (!breeze_tts_path.empty()) {
        const auto parent = std::filesystem::path(breeze_tts_path).parent_path();
        if (breeze_dec_path.empty()) {
            if (!qwen3_dec_path.empty() && std::filesystem::exists(qwen3_dec_path)) {
                breeze_dec_path = qwen3_dec_path;
            } else {
                const std::vector<std::filesystem::path> cands = {
                    parent / "qwen3-tts-decoder-12hz-f16.gguf",
                    parent / "breeze-tts-2-decoder-12hz-f16.gguf",
                    parent.parent_path() / "qwen3-tts" / "qwen3-tts-decoder-12hz-f16.gguf",
                    parent / "qwen3-tts-decoder-12hz-q8_0.gguf",
                };
                for (const auto & p : cands) {
                    if (std::filesystem::exists(p)) { breeze_dec_path = p.string(); break; }
                }
            }
        }
        if (breeze_enc_path.empty()) {
            for (const char * cand : {"breeze-tts-2-encoder-12hz-f16.gguf", "qwen3-tts-encoder-12hz-f16.gguf"}) {
                const auto p = parent / cand;
                if (std::filesystem::exists(p)) { breeze_enc_path = p.string(); break; }
            }
        }
    }
    const bool want_breeze = !breeze_tts_path.empty() && !breeze_dec_path.empty();
    const bool want_stt    = !stt_path.empty();
    const bool want_omni   = !omni_path.empty();
    const bool want_spkid  = !speaker_id_path.empty();
    const bool want_wake   = !wake_path.empty();
    const bool want_rest   = !restorer_path.empty();
    const bool want_over   = !overtone_path.empty();
    const bool want_ap_bwe = !ap_bwe_path.empty();
    const bool want_srota  = !srota_turn_path.empty();
    const bool want_diar   = !diarizer_path.empty();
    const bool want_vox    = !voxlock_path.empty();
    if (!want_reverb && !want_kale && !want_kokoro && !want_qwen3 && !want_breeze && !want_stt && !want_omni && !want_spkid && !want_wake && !want_rest && !want_over && !want_ap_bwe && !want_srota && !want_diar && !want_vox && audio_filter_model.empty()) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    ServerState state;
    {
        std::string key_err;
        if (!llama_voice::load_api_key_secret(api_key_file, state.api_key, "VOICE_API_KEY", &key_err)) {
            std::fprintf(stderr, "Error: %s\n", key_err.c_str());
            return EXIT_FAILURE;
        }
        state.server_alias   = server_alias;
        state.server_threads = lopts.cpu_threads;
    }
    state.reverb_path    = reverb_path;
    state.dac_path       = dac_path;
    state.reverb_lazy    = reverb_lazy;
    state.omnivoice_path      = omnivoice_path;
    state.omnivoice_lazy      = omnivoice_lazy;
    state.omnivoice_prefer_fr = omnivoice_prefer_fr;
    state.clone_encoder_path = want_reverb ? clone_encoder_path : "";
    state.voices_dir     = voices_dir;
    state.cues_dir       = cues_dir;
    state.default_reverb_opts = def_sopts;
    state.kale_path      = kale_path;
    state.kokoro_path    = kokoro_path;
    state.kokoro_lazy    = kokoro_lazy;
    state.qwen3_tts_path      = qwen3_tts_path;
    state.qwen3_dec_path      = qwen3_dec_path;
    state.qwen3_tts_lazy      = qwen3_tts_lazy;
    state.qwen3_tts_force_cpu = qwen3_tts_force_cpu;
    state.breeze_tts_path      = breeze_tts_path;
    state.breeze_dec_path      = breeze_dec_path;
    state.breeze_enc_path      = breeze_enc_path;
    state.breeze_tts_lazy      = breeze_tts_lazy;
    state.breeze_tts_force_cpu = breeze_tts_force_cpu;
    state.lazy_idle_s    = lazy_idle_s;
    state.stt_path              = stt_path;
    state.lazy_whisper_stt_path = lazy_whisper_stt_path;
    state.stt_is_cohere      = want_stt && llama_voice::CohereAsrModel::is_cohere_asr_gguf(stt_path);
    state.stt_is_whisper     = want_stt && !state.stt_is_cohere && llama_voice::WhisperSttModel::is_whisper_gguf(stt_path);
    state.stt_clean_mode      = stt_clean_mode;
    state.stt_word_timestamps = stt_word_timestamps;
    state.stt_load_align      = stt_load_align;
    state.realtime_lead_ms    = realtime_lead_ms;
    state.stt_lang           = stt_lang;
    state.stt_translate      = stt_translate;
    state.omni_path          = omni_path;
    state.speaker_id_path        = speaker_id_path;
    state.speaker_dir            = speaker_dir;
    state.speaker_memory_dir     = !speaker_memory_dir.empty()
                                     ? speaker_memory_dir
                                     : (!speaker_dir.empty() ? (std::filesystem::path(speaker_dir) / "memory").string() : std::string{});
    state.speaker_tag_transcript = speaker_tag_transcript;
    state.speaker_auto_adapt     = speaker_auto_adapt;
    state.speaker_auto_guest     = speaker_auto_guest;
    {
        std::vector<std::string> mem_blocked = {"unknown", "jarvis_self", "assistant", "system"};
        for (const auto & bs : wake_block_speakers) mem_blocked.push_back(bs);
        state.speaker_memory.set_blocked_speakers(mem_blocked);
        if (!state.speaker_memory_dir.empty()) {
            const int mem_n = state.speaker_memory.set_storage_dir(state.speaker_memory_dir);
            if (mem_n > 0) {
                std::fprintf(stderr, "[Server] Loaded local speaker memory for %d member(s) from %s\n",
                             mem_n, state.speaker_memory_dir.c_str());
            }
        }
    }
    state.vad_path               = vad_path;
    state.vad_threshold          = vad_threshold;
    state.wyoming_server_vad           = wyoming_server_vad;
    state.wyoming_vad_silence_ms       = wyoming_vad_silence_ms;
    state.wyoming_vad_timeout_s        = wyoming_vad_timeout_s;
    state.wyoming_smart_eos            = wyoming_smart_eos;
    state.wyoming_smart_eos_ms         = wyoming_smart_eos_ms;
    state.wyoming_smart_eos_dangling_ms = wyoming_smart_eos_dangling_ms;
    state.isolator_path       = audio_filter_model;
    state.restorer_path       = restorer_path;
    state.restorer_force_cpu  = restorer_force_cpu;
    state.restorer_cutoff_hz     = restorer_cutoff_hz;
    state.tts_restorer_cutoff_hz = tts_restorer_cutoff_hz;
    state.tts_restore_enabled    = tts_restore_enabled;
    state.tts_restore_48k        = tts_restore_48k;
    state.overtone_path          = overtone_path;
    state.overtone_lazy          = overtone_lazy;
    state.overtone_force_cpu     = overtone_force_cpu;
    state.overtone_pause_gate    = overtone_pause_gate;
    state.tts_overtone_enabled   = tts_overtone_enabled;
    state.ap_bwe_path            = ap_bwe_path;
    state.ap_bwe_lazy            = ap_bwe_lazy;
    state.ap_bwe_force_cpu       = ap_bwe_force_cpu;
    state.ap_bwe_pause_gate      = ap_bwe_pause_gate;
    state.tts_ap_bwe_enabled     = tts_ap_bwe_enabled;
    if (!omni_voices_spec.empty()) {
        std::string cur;
        auto push_ov = [&](std::string tok) {
            tok = llama_voice::VoiceDirectives::to_lower_ascii(llama_voice::VoiceDirectives::trim(tok));
            if (tok.empty()) return;
            if (tok == "all" || tok == "*") state.omni_voices_all = true;
            else state.omni_voices_list.push_back(std::move(tok));
        };
        for (char c : omni_voices_spec) {
            if (c == ',' || c == ';') { push_ov(cur); cur.clear(); }
            else cur.push_back(c);
        }
        push_ov(cur);
    }
    state.breeze_actor_auto = breeze_actor_auto;
    state.qwen3_actor_auto  = qwen3_actor_auto;
    if (!breeze_voices_spec.empty()) {
        std::string cur;
        auto push_bv = [&](std::string tok) {
            tok = llama_voice::VoiceDirectives::to_lower_ascii(llama_voice::VoiceDirectives::trim(tok));
            if (tok.empty()) return;
            if (tok == "all" || tok == "*") state.breeze_voices_all = true;
            else state.breeze_voices_list.push_back(std::move(tok));
        };
        for (char c : breeze_voices_spec) {
            if (c == ',' || c == ';') { push_bv(cur); cur.clear(); }
            else cur.push_back(c);
        }
        push_bv(cur);
    }
    state.srota_turn_path     = srota_turn_path;
    state.srota_turn_force_cpu = srota_turn_force_cpu;
    state.srota_turn_va_hint  = srota_turn_va_hint;
    state.diarizer_path       = diarizer_path;
    state.diarizer_force_cpu  = diarizer_force_cpu;
    state.diarizer_preset     = diarizer_preset;
    state.voxlock_path        = voxlock_path;
    state.wake_voxlock_mode   = wake_voxlock_mode;
    state.llm_bridge_ack        = llm_bridge_ack;
    state.speculative_prefill   = speculative_prefill;
    state.cohere_alignatt       = cohere_alignatt;
    state.cohere_stream_latency = stt_stream_latency;
    state.npu_policy.enabled  = npu_sidecar_enable;
    {
        std::string npu_msg;
        const bool npu_ok = state.npu.init(state.npu_policy, &npu_msg);
        if (npu_sidecar_enable) {
            std::fprintf(stderr, "[Server] AMD XDNA NPU sidecar: %s (%s)\n", npu_ok ? "READY" : "FALLBACK->CPU", npu_msg.c_str());
        }
    }
    state.isolator_is_dpdfnet = !audio_filter_model.empty() && llama_voice::DpdfNetModel::is_dpdfnet_gguf(audio_filter_model);
    state.audio_filter_attn_limit_db = audio_filter_attn_limit_db;
    state.audio_filter_natural       = audio_filter_natural;
    state.audio_filter_adaptive      = audio_filter_adaptive;
    state.stt_decode_opts            = stt_decode_opts;
    state.stt_base_hotwords          = stt_hotwords;
    state.stt_hotwords_file          = stt_hotwords_file;
    state.pronunciations_file        = pronunciations_file;
    state.refresh_pronunciations_locked(true);
    if (state.isolator_is_dpdfnet && audio_filter_attn_limit_db >= 0.0f) {
        state.audio_filter_blend = std::clamp(1.0f - std::pow(10.0f, -audio_filter_attn_limit_db / 20.0f), 0.0f, 1.0f);
    } else {
        state.audio_filter_blend = audio_filter_blend;
    }
    state.wake_path          = wake_path;
    wake_cfg.peak_settle_strong = wake_strong_thresh;
    state.wake_cfg       = wake_cfg;
    state.wake_flag_file          = wake_flag_file;
    state.wake_log_dir            = wake_log_dir;
    if (!wake_log_dir.empty()) {
        state.load_recent_wake_events_from((std::filesystem::path(wake_log_dir) / "events.jsonl").string());
    } else if (!wake_events_path.empty()) {
        state.load_recent_wake_events_from(wake_events_path);
    }
    state.wake_preroll_ms         = wake_preroll_ms;
    state.voice_context_file      = voice_context_file;
    if (!state.voice_context_file.empty()) {
        std::lock_guard<std::mutex> lk(state.last_wake_mu);
        state.flush_voice_context_file_locked();
    }
    state.aec_enabled             = aec_enabled;
    state.aec_cfg                 = aec_cfg;
    if (const char * ev_dr0 = std::getenv("GGML_ARIFI_DEREVERB"); ev_dr0 && ev_dr0[0] == '0') {
        dereverb_enabled = false;
    }
    state.beamform_enabled        = beamform_enabled;
    state.beamform_cfg            = beamform_cfg;
    state.dereverb_enabled        = dereverb_enabled;
    state.dereverb_cfg            = dereverb_cfg;
    state.wake_verify             = wake_verify;
    state.wake_verify_strong      = wake_verify_strong;
    state.wake_strong_thresh      = wake_strong_thresh;
    state.wake_owner_min_cos        = wake_owner_min_cos;
    state.wake_block_min_cos        = wake_block_min_cos;
    state.wake_nearmiss_min_logprob = wake_nearmiss_min_logprob;
    state.wake_followup_s           = wake_followup_s;
    if (const char * fm = std::getenv("GGML_ARIFI_FOLLOWUP_MAX_TURNS"); fm && fm[0]) {
        state.wake_followup_max_turns = std::clamp(std::atoi(fm), 1, 20);
    }
    state.wake_vad_spotter          = wake_vad_spotter;
    if (const char * ev_llr = std::getenv("GGML_ARIFI_WAKE_LLR"); ev_llr && ev_llr[0] == '0') {
        wake_llr = false;
    }
    state.wake_llr                  = wake_llr;
    state.wake_vad_min_logprob      = wake_vad_min_logprob;
    state.wake_vad_cooldown_s       = wake_vad_cooldown_s;
    state.wake_custom_phrases       = wake_custom_phrases;
    state.wake_block_speakers     = wake_block_speakers;
    state.wake_playback_flag_file = wake_playback_flag_file;
    state.wake_playback_floor     = wake_playback_floor;
    state.load_opts            = lopts;
    state.stt_force_cpu        = stt_force_cpu;
    state.speaker_id_force_cpu = speaker_id_force_cpu;
    state.tts_force_cpu        = tts_force_cpu;
    state.cpu_affinity_spec    = cpu_affinity_spec;
    state.wake_prewarm_url     = wake_prewarm_url;
    state.wake_prewarm_cooldown_s = wake_prewarm_cooldown_s;
    state.llm_cfg              = llm_cfg;
    state.idle_sleep_s         = idle_sleep_s;
    {
        // Active-turn GPU keep-alive: opt-in on Linux/Windows (default OFF since high DPM locks clocks),
        // auto-enabled on Apple Metal unless GGML_ARIFI_GPU_KEEPALIVE=0 or --no-gpu-keepalive.
        const char * env_ka = std::getenv("GGML_ARIFI_GPU_KEEPALIVE");
        if (gpu_keepalive_cli >= 0) {
            state.gpu_keepalive_enabled = (gpu_keepalive_cli != 0);
        } else if (env_ka && env_ka[0]) {
            state.gpu_keepalive_enabled = (std::strcmp(env_ka, "0") != 0);
        } else {
#ifdef __APPLE__
            state.gpu_keepalive_enabled = lopts.use_vulkan;
#else
            state.gpu_keepalive_enabled = false;
#endif
        }
    }
    std::string err;
    if (!cpu_affinity_spec.empty()) {
        std::string aff_err;
        if (llama_voice::platform::set_process_cpu_affinity(cpu_affinity_spec, &aff_err)) {
            std::fprintf(stderr, "[Server] Pinned process CPU affinity to cores: %s\n", cpu_affinity_spec.c_str());
        } else {
            std::fprintf(stderr, "Warning: --cpu-affinity %s skipped (%s)\n", cpu_affinity_spec.c_str(), aff_err.c_str());
        }
    }
    if (!wake_prewarm_url.empty()) {
        std::fprintf(stderr, "[Server] Wake-word LLM pre-warm enabled -> %s (cooldown=%ds)\n",
                     wake_prewarm_url.c_str(), wake_prewarm_cooldown_s);
    }
    const auto t_load0 = std::chrono::steady_clock::now();
    const bool want_any_gpu = (want_reverb && state.use_gpu_for_tts()) ||
                              (want_kokoro && state.use_gpu_for_tts()) ||
                              (want_stt && state.use_gpu_for_stt()) ||
                              (want_omni && lopts.use_vulkan) ||
                              (want_spkid && state.use_gpu_for_speaker_id()) ||
                              (!audio_filter_model.empty() && audio_filter_blend > 0.0f && !state.isolator_is_dpdfnet && lopts.use_vulkan);
    if (want_any_gpu) {
        (void) state.ensure_gpu_backend_locked();
    }
    if (want_reverb) {
        auto ropts = lopts;
        ropts.use_vulkan     = state.use_gpu_for_tts();
        ropts.shared_backend = ropts.use_vulkan ? state.shared_gpu_backend() : nullptr;
        ropts.shared_allocr  = ropts.use_vulkan ? state.shared_gpu_allocr() : nullptr;
        if (state.reverb_lazy) {
            if (!state.pipeline.load_dac_only(dac_path, ropts, &err)) {
                std::fprintf(stderr, "Failed to load shared HiggsDAC: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            std::fprintf(stderr, "[Server] Reverb-TTS lazy mode enabled (0 MiB idle VRAM; shared 43 MiB HiggsDAC hot, idle_evict=%ds)\n",
                         state.lazy_idle_s);
        } else {
            if (!state.pipeline.load(reverb_path, dac_path, ropts, &err)) {
                std::fprintf(stderr, "Failed to load Reverb TTS pipeline: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.reverb_last_used_ms.store(ServerState::now_ms());
        }
        llama_voice::platform::trim_heap();
    }
    if (state.has_omnivoice()) {
        if (state.omnivoice_lazy) {
            std::fprintf(stderr, "[Server] OmniVoice configured in LAZY mode (0 MiB idle; auto-loads on Arabic/Romanian/600+ langs, idle eviction=%ds): %s\n",
                         state.lazy_idle_s, state.omnivoice_path.c_str());
        } else {
            if (!state.ensure_omnivoice_loaded_locked(&err)) {
                std::fprintf(stderr, "Failed to load OmniVoice: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
    }
    if (state.has_lazy_whisper()) {
        std::fprintf(stderr, "[Server] Fallback Whisper STT configured in LAZY mode (0 MiB idle; auto-loads on non-Cohere langs e.g. ro, idle eviction=%ds): %s\n",
                     state.lazy_idle_s, state.lazy_whisper_stt_path.c_str());
    }
    if (want_kale) {
        llama_voice::KaleLoadOptions kopts;
        kopts.cpu_threads = lopts.cpu_threads;
        if (!state.kale.load(kale_path, kopts, &err)) {
            std::fprintf(stderr, "Failed to load Kale-TTS Nano: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        llama_voice::platform::trim_heap();
    }
    if (want_kokoro) {
        if (state.kokoro_lazy || (want_reverb && idle_sleep_s > 0)) {
            state.kokoro_lazy = true;
            // Zero-RAM / zero-VRAM metadata-only voice list read (< 1 ms):
            // skips allocating 216 MiB at boot; wakes transparently in ~196 ms on first Kokoro request!
            state.kokoro_voices_cache = llama_voice::KokoroTtsModel::peek_voices(kokoro_path);
            if (state.kokoro_voices_cache.empty()) {
                std::fprintf(stderr, "Failed to read Kokoro-82M metadata from: %s\n", kokoro_path.c_str());
                return EXIT_FAILURE;
            }
            std::fprintf(stderr, "[Server] Kokoro-82M lazy mode enabled (%zu voices indexed, 0 MB RAM/VRAM until first request, idle_evict=%ds)\n",
                         state.kokoro_voices_cache.size(), state.lazy_idle_s);
        } else {
            llama_voice::KokoroLoadOptions kopts;
            kopts.use_vulkan     = state.use_gpu_for_tts();
            kopts.gpu_device     = lopts.gpu_device;
            kopts.cpu_threads    = lopts.cpu_threads;
            kopts.shared_backend = kopts.use_vulkan ? state.shared_gpu_backend() : nullptr;
            kopts.shared_allocr  = kopts.use_vulkan ? state.shared_gpu_allocr() : nullptr;
            if (!state.kokoro.load(kokoro_path, kopts, &err)) {
                std::fprintf(stderr, "Failed to load Kokoro-82M: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.kokoro_voices_cache = state.kokoro.voices();
            state.kokoro_last_used_ms.store(ServerState::now_ms());
            llama_voice::platform::trim_heap();
        }
    }
    if (want_qwen3) {
        if (state.qwen3_tts_lazy) {
            state.qwen3_tts_speakers_cache = llama_voice::Qwen3TtsModel::peek_speakers(qwen3_tts_path);
            if (state.qwen3_tts_speakers_cache.empty()) {
                std::fprintf(stderr, "Failed to read Qwen3-TTS metadata from: %s\n", qwen3_tts_path.c_str());
                return EXIT_FAILURE;
            }
            std::fprintf(stderr, "[Server] Qwen3-TTS-12Hz lazy mode enabled (%zu speakers indexed, 0 MB RAM/VRAM until first request, idle_evict=%ds)\n",
                         state.qwen3_tts_speakers_cache.size(), state.lazy_idle_s);
        } else {
            llama_voice::Qwen3TtsLoadOptions qopts;
            qopts.use_vulkan     = state.use_gpu_for_qwen3_tts();
            qopts.gpu_device     = lopts.gpu_device;
            qopts.cpu_threads    = lopts.cpu_threads;
            qopts.shared_backend = qopts.use_vulkan ? state.shared_gpu_backend() : nullptr;
            qopts.shared_allocr  = qopts.use_vulkan ? state.shared_gpu_allocr() : nullptr;
            if (!state.qwen3_tts.load(qwen3_tts_path, qwen3_dec_path, qopts, &err)) {
                std::fprintf(stderr, "Failed to load Qwen3-TTS-12Hz: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.qwen3_tts_speakers_cache = state.qwen3_tts.list_speakers();
            state.qwen3_tts_last_used_ms.store(ServerState::now_ms());
            llama_voice::platform::trim_heap();
        }
    }
    if (want_breeze) {
        if (state.breeze_tts_lazy) {
            if (!llama_voice::BreezeTtsModel::is_breeze_tts_gguf(breeze_tts_path)) {
                std::fprintf(stderr, "Failed to verify Breeze-TTS-2 GGUF metadata from: %s\n", breeze_tts_path.c_str());
                return EXIT_FAILURE;
            }
            std::fprintf(stderr, "[Server] Breeze-TTS-2 lazy mode enabled (0 MB RAM/VRAM until first request, enc=%s, idle_evict=%ds)\n",
                         breeze_enc_path.empty() ? "none" : "ready", state.lazy_idle_s);
        } else {
            if (!state.ensure_breeze_tts_loaded_locked(&err)) {
                std::fprintf(stderr, "Failed to load Breeze-TTS-2: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
    }
    if (want_stt) {
        const bool stt_gpu = state.use_gpu_for_stt();
        if (state.stt_is_cohere) {
            llama_voice::CohereAsrLoadOptions copts;
            copts.use_vulkan     = stt_gpu;
            copts.gpu_device     = lopts.gpu_device;
            copts.cpu_threads    = lopts.cpu_threads;
            copts.shared_backend = stt_gpu ? state.shared_gpu_backend() : nullptr;
            copts.shared_allocr  = stt_gpu ? state.shared_gpu_allocr() : nullptr;
            copts.load_align     = state.stt_load_align;
            if (!state.cohere_stt.load(stt_path, copts, &err)) {
                std::fprintf(stderr, "Failed to load Cohere Transcribe 2.0 STT model: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.refresh_hotwords_locked(true);
        } else if (state.stt_is_whisper) {
            llama_voice::WhisperLoadOptions wopts;
            wopts.use_vulkan     = stt_gpu;
            wopts.gpu_device     = lopts.gpu_device;
            wopts.cpu_threads    = lopts.cpu_threads;
            wopts.shared_backend = stt_gpu ? state.shared_gpu_backend() : nullptr;
            if (!state.whisper_stt.load(stt_path, wopts, &err)) {
                std::fprintf(stderr, "Failed to load Whisper STT model: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.refresh_hotwords_locked(true);
        } else {
            llama_voice::MoonshineLoadOptions mopts;
            mopts.use_vulkan     = stt_gpu;
            mopts.gpu_device     = lopts.gpu_device;
            mopts.cpu_threads    = lopts.cpu_threads;
            mopts.shared_backend = stt_gpu ? state.shared_gpu_backend() : nullptr;
            mopts.shared_allocr  = stt_gpu ? state.shared_gpu_allocr() : nullptr;
            if (!state.stt.load(stt_path, mopts, &err)) {
                std::fprintf(stderr, "Failed to load STT model: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.refresh_hotwords_locked(true);
        }
        llama_voice::platform::trim_heap();
        if (!transcript_rules_path.empty()) {
            if (!state.transcript_rules.load_json(transcript_rules_path, &err)) {
                std::fprintf(stderr, "Failed to load transcript rules: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
        if (!audio_filter_cmd.empty() && audio_filter_model.empty() && audio_filter_blend > 0.0f) {
            state.audio_filter = std::make_unique<llama_voice::StreamingAudioFilter>(
                split_cmdline(audio_filter_cmd), audio_filter_blend);
            (void) state.audio_filter->start();
        }
        if (!chatter_gate_model.empty() || !chatter_gate_cmd.empty()) {
            llama_voice::ChatterGate::Config cg;
            cg.native_model_path = chatter_gate_model;
            cg.agent             = chatter_agent;
            cg.cpu_threads       = std::min(4, std::max(1, lopts.cpu_threads));
            cg.argv              = split_cmdline(chatter_gate_cmd);
            cg.drop_below        = chatter_drop_below;
            cg.open_below        = chatter_open_below;
            cg.strong_wake_peak  = wake_strong_thresh;
            cg.wake_events_path  = wake_events_path;
            state.chatter_gate   = std::make_unique<llama_voice::ChatterGate>(std::move(cg));
            (void) state.chatter_gate->start();
        }
    }
    if (!audio_filter_model.empty() && audio_filter_blend > 0.0f) {
        if (state.isolator_is_dpdfnet) {
            if (!state.dpdfnet.load(audio_filter_model, &err)) {
                std::fprintf(stderr, "Failed to load native DPDFNet GGUF: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
            state.dpdfnet_stream_state = state.dpdfnet.make_state();
            std::fprintf(stderr, "[Server] Loaded DPDFNet (%s, %s, %dHz, dprnn=%d, 0 MB VRAM)\n",
                         state.dpdfnet.config().profile.c_str(), state.dpdfnet.backend_name().c_str(),
                         state.dpdfnet.config().sample_rate, state.dpdfnet.config().dprnn_blocks);
        } else {
            llama_voice::VoiceIsolatorLoadOptions iopts;
            iopts.use_vulkan     = lopts.use_vulkan;
            iopts.gpu_device     = lopts.gpu_device;
            iopts.cpu_threads    = lopts.cpu_threads;
            iopts.shared_backend = state.shared_gpu_backend();
            if (!state.voice_isolator.load(audio_filter_model, iopts, &err)) {
                std::fprintf(stderr, "Failed to load native VoiceIsolator GGUF: %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
    }
    if (want_omni) {
        llama_voice::OmniLoadOptions oopts;
        oopts.use_vulkan     = lopts.use_vulkan;
        oopts.gpu_device     = lopts.gpu_device;
        oopts.cpu_threads    = lopts.cpu_threads;
        oopts.shared_backend = state.shared_gpu_backend();
        if (!state.omni.load(omni_path, oopts, &err)) {
            std::fprintf(stderr, "Failed to load Omni audio encoder: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
    }
    if (want_spkid) {
        const bool spk_gpu = state.use_gpu_for_speaker_id();
        llama_voice::SpeakerIdLoadOptions sopts_id;
        sopts_id.use_vulkan     = spk_gpu;
        sopts_id.gpu_device     = lopts.gpu_device;
        sopts_id.cpu_threads    = lopts.cpu_threads;
        sopts_id.shared_backend = spk_gpu ? state.shared_gpu_backend() : nullptr;
        sopts_id.shared_allocr  = spk_gpu ? state.shared_gpu_allocr() : nullptr;
        if (!state.speaker_id.load(speaker_id_path, sopts_id, &err)) {
            std::fprintf(stderr, "Failed to load Speaker ID model: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (!speaker_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(speaker_dir, ec);
            const int loaded_n = state.speaker_id.load_gallery_dir(speaker_dir, &err);
            state.sync_speaker_cards_cache_unlocked();
            if (loaded_n > 0) {
                std::fprintf(stderr, "[Server] Loaded %d persisted speaker profile(s) from %s\n", loaded_n, speaker_dir.c_str());
            }
        }
        for (const auto & kv : speaker_refs) {
            std::vector<float> ref_a;
            uint32_t ref_sr = 0;
            if (llama_voice::io::read_audio_file(kv.second, ref_a, ref_sr)) {
                auto er = state.speaker_id.embed(ref_a, ref_sr);
                state.speaker_id.enroll(kv.first, er.embedding);
                std::fprintf(stderr, "[Server] Enrolled speaker '%s' from %s\n", kv.first.c_str(), kv.second.c_str());
            } else {
                std::fprintf(stderr, "Warning: failed to read speaker ref %s (%s)\n", kv.first.c_str(), kv.second.c_str());
            }
        }
        if (!speaker_refs.empty() && !speaker_dir.empty()) {
            (void) state.speaker_id.save_gallery_dir(speaker_dir);
        }
        if (idle_sleep_s > 0 && speaker_refs.empty()) {
            state.speaker_id.unload();
        }
    }
    if (!vad_path.empty()) {
        if (!state.vad.load(vad_path, &err)) {
            std::fprintf(stderr, "Failed to load Silero VAD GGUF: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        std::fprintf(stderr, "[Server] Loaded native Silero VAD v5 GGUF (%s, thresh=%.2f, 0 VRAM, wyoming_server_vad=%s eos=%dms smart_eos=%s(%dms/%dms) timeout=%.0fs)\n",
                     vad_path.c_str(), vad_threshold,
                     state.wyoming_server_vad_active() ? "ON (requires_external_vad=false)" : "OFF",
                     state.wyoming_vad_silence_ms,
                     state.wyoming_smart_eos_active() ? "ON" : "OFF",
                     state.wyoming_smart_eos_ms, state.wyoming_smart_eos_dangling_ms,
                     state.wyoming_vad_timeout_s);
    }
    if (want_wake) {
        if (!state.wake.load(wake_path, &err)) {
            std::fprintf(stderr, "Failed to load openWakeWord GGUF: %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (wake_denoise) {
            const llama_voice::DpdfNetModel * wake_dp = nullptr;
            if (!wake_denoise_model.empty() && wake_denoise_model != audio_filter_model) {
                if (!state.wake_dpdfnet.load(wake_denoise_model, &err)) {
                    std::fprintf(stderr, "Failed to load wake DPDFNet GGUF: %s\n", err.c_str());
                    return EXIT_FAILURE;
                }
                if (state.wake_dpdfnet.config().sample_rate != 16000) {
                    std::fprintf(stderr, "Warning: --wake-denoise-model must be 16 kHz (got %d Hz); skipping wake DPDFNet\n",
                                 state.wake_dpdfnet.config().sample_rate);
                } else {
                    wake_dp = &state.wake_dpdfnet;
                }
            } else if (state.dpdfnet.is_loaded() && state.dpdfnet.config().sample_rate == 16000) {
                wake_dp = &state.dpdfnet;
            } else if (!wake_denoise_model.empty()) {
                if (!state.wake_dpdfnet.load(wake_denoise_model, &err)) {
                    std::fprintf(stderr, "Failed to load wake DPDFNet GGUF: %s\n", err.c_str());
                    return EXIT_FAILURE;
                }
                if (state.wake_dpdfnet.config().sample_rate == 16000) wake_dp = &state.wake_dpdfnet;
            }
            if (wake_dp) {
                state.wake_cfg.dpdfnet_model = wake_dp;
                std::fprintf(stderr, "[Server] Wake always-on neural DPDFNet enabled (%s, thresh=%.2f, blend=%.2f, 0 VRAM)\n",
                             wake_dp->config().profile.c_str(), state.wake_cfg.dpdfnet_threshold, state.wake_cfg.dpdfnet_blend);
            } else {
                std::fprintf(stderr, "Warning: --wake-denoise requested but no 16 kHz DPDFNet model available\n");
            }
        }
        if (state.wake_preroll_ms > 0) {
            std::fprintf(stderr, "[Server] One-breath wake-to-STT pre-roll enabled (%d ms)\n", state.wake_preroll_ms);
        }
    }
    state.last_activity_ms.store(ServerState::now_ms());

    auto register_voice = [&](const std::string & name_override, const std::string & path) {
        llama_voice::VoiceProfile vp;
        if (!vp.load_auto(path, &err)) {
            std::fprintf(stderr, "Warning: skipping voice %s (%s)\n", path.c_str(), err.c_str());
            return;
        }
        const std::string base_name = name_override.empty() ? vp.name : name_override;
        const std::string src_dir   = std::filesystem::path(path).parent_path().string();
        state.register_voice_profile_unlocked(base_name, std::move(vp), src_dir);
    };

    for (const auto & spec : voice_specs) {
        const size_t eq = spec.find('=');
        if (eq != std::string::npos) {
            register_voice(spec.substr(0, eq), spec.substr(eq + 1));
        } else {
            register_voice("", spec);
        }
    }
    if (!voices_dir.empty() && std::filesystem::is_directory(voices_dir)) {
        for (const auto & ent : std::filesystem::directory_iterator(voices_dir)) {
            const auto fn  = ent.path().filename().string();
            const auto ext = ent.path().extension().string();
            if (fn.size() > 10 && fn.compare(fn.size() - 10, 10, ".expr.json") == 0) {
                continue;
            }
            if (ext == ".json" || ext == ".voice") {
                register_voice("", ent.path().string());
            }
        }
    }
    {
        std::string eff_cues_dir = cues_dir;
        if (eff_cues_dir.empty() && !voices_dir.empty()) {
            const auto candidate = std::filesystem::path(voices_dir) / "cues";
            std::error_code ec;
            if (std::filesystem::is_directory(candidate, ec)) eff_cues_dir = candidate.string();
        }
        if (!eff_cues_dir.empty()) {
            const size_t n_cues = state.cue_lib.load_dir(eff_cues_dir, 24000);
            if (n_cues > 0) {
                std::fprintf(stderr, "[Server] Loaded %zu nonverbal audio cue(s) from %s (0 MB VRAM)\n",
                             n_cues, eff_cues_dir.c_str());
            }
        }
    }
    if (want_reverb && state.voices.empty() && state.clone_encoder_path.empty()) {
        std::fprintf(stderr, "Error: no valid Reverb voices loaded\n");
        return EXIT_FAILURE;
    }
    if (state.default_voice.empty() && want_kale && !state.kale.voices().empty()) {
        state.default_voice = state.kale.voices()[0].name;
    }
    if (state.default_voice.empty() && want_kokoro && !state.kokoro_voices_cache.empty()) {
        state.default_voice = "af_heart";
    }
    if (!default_voice_arg.empty() &&
        (state.voices.count(default_voice_arg) || (want_kale && state.kale.has_voice(default_voice_arg)) ||
         (want_kokoro && state.has_kokoro_voice_cached(default_voice_arg)))) {
        state.default_voice = default_voice_arg;
    }
    if (!kale_default_voice_arg.empty() && want_kale && state.kale.has_voice(kale_default_voice_arg)) {
        state.kale_default_voice = kale_default_voice_arg;
    }
    state.sync_voices_meta_locked();
    if (want_spkid) state.sync_speaker_cards_cache_unlocked();

    // Warmup GPU shaders before opening sockets so first live request has zero lazy-compile latency
    const auto t_warm0 = std::chrono::steady_clock::now();
    if (want_reverb && !state.reverb_lazy && !state.voices.empty()) {
        // Warm all 3 Vulkan Q8_0 GEMM + FlashAttention tile buckets (<=32, 33..47, >=48 coopmat1) in
        // 1-step passes so RADV compiles every masked/unmasked pipeline before the first live utterance
        // (eliminates the +318 ms cold-first-reply stall on mid-short 33..47 frame smart-home replies!).
        llama_voice::SynthesisOptions wopts = state.voices.begin()->second.defaults;
        wopts.sampler.steps = 1;
        (void) state.synthesize_locked("Ready.", state.voices.begin()->first, &wopts);
        (void) state.synthesize_locked("Systems are online now.", state.voices.begin()->first, &wopts);
        (void) state.synthesize_locked("The quick brown fox jumps over the lazy dog and settles quietly.",
                                       state.voices.begin()->first, &wopts);
    }
    if (want_kale) {
        llama_voice::KaleSynthOptions kopts;
        kopts.voice = "kenzie";
        (void) state.synthesize_kale_locked("Ready.", kopts);
    }
    if (want_kokoro && state.kokoro.is_loaded()) {
        llama_voice::KokoroSynthOptions kopts;
        kopts.voice = state.kokoro.resolve_voice("af_heart");
        // Dual-bucket warmup (short L<=16 + medium L>32) so first real sentence hits ~250ms with zero Vulkan JIT stall!
        (void) state.synthesize_kokoro_locked("Ready.", kopts);
        (void) state.synthesize_kokoro_locked("The quick brown fox jumps over the lazy dog and settles quietly.", kopts);
    }
    if (want_stt) {
        std::vector<float> z(24000, 0.0f);
        (void) state.transcribe_locked(z, 16000);
        if (state.has_isolator() && state.iso_stream_acquire()) {
            std::vector<int16_t> z16(4800, 0);
            state.iso_stream_push_locked(std::span<const int16_t>(z16.data(), 3200));
            state.iso_stream_push_locked(std::span<const int16_t>(z16.data() + 3200, 1600));
            (void) state.iso_stream_finish_locked();
        }
        // Pre-warm ALL Moonshine incremental streaming tail buckets (N=1..8 mmvq, aligned/unaligned
        // small/medium/large matmul & flash-attn, plus multi-token cached decoder pos=0,1) so Turn #1
        // and every real-world utterance length runs at ~25-45ms with ZERO lazy Vulkan JIT spikes!
        if (state.stt_is_moonshine() && (!state.has_any_audio_filter() || state.isolator_is_dpdfnet)) {
            state.stt_warmup_streaming_locked();
        }
    }
    if (want_omni) {
        std::vector<float> z(16000, 0.0f);
        (void) state.encode_omni_locked(z, 16000);
    }
    if (want_spkid && state.speaker_id.is_loaded()) {
        std::vector<float> z(16000, 0.0f);
        llama_voice::SpeakerMatch dm;
        (void) state.embed_speaker_locked(z, 16000, "", dm);
    }
    if (want_rest) {
        const bool rest_gpu = state.use_gpu_for_restorer();
        llama_voice::SpeechRestorerLoadOptions ropts;
        ropts.use_vulkan     = rest_gpu;
        ropts.gpu_device     = lopts.gpu_device;
        ropts.cpu_threads    = lopts.cpu_threads;
        ropts.shared_backend = rest_gpu ? state.shared_gpu_backend() : nullptr;
        if (!state.restorer.load(restorer_path, ropts, &err)) {
            std::fprintf(stderr, "Failed to load Speech Restorer (Engine #15): %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (rest_gpu) state.restorer.set_shared_allocr(state.shared_gpu_allocr());
        std::vector<float> z(48000, 0.0f);
        (void) state.restorer.restore(z, 48000);
        std::fprintf(stderr, "[Server] Loaded Engine #15 LavaSR v2 Restorer (%s, %.1f MiB, cutoff=%.0f Hz)\n",
                     state.restorer.backend_name().c_str(), state.restorer.weight_bytes() / (1024.0 * 1024.0), restorer_cutoff_hz);
    }
    if (want_over) {
        if (overtone_lazy) {
            std::fprintf(stderr, "[Server] Engine #22 Overtone configured in lazy mode (0 MiB idle VRAM; wakes on /v1/audio/overtone or overtone=true, unloads after %ds idle)\n",
                         lazy_idle_s);
        } else {
            std::lock_guard<std::mutex> lk(state.synth_mu);
            if (!state.ensure_overtone_loaded_locked(&err)) {
                std::fprintf(stderr, "Failed to load Overtone (Engine #22): %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
    }
    if (want_ap_bwe) {
        if (ap_bwe_lazy) {
            std::fprintf(stderr, "[Server] Engine #23 AP-BWE configured in lazy mode (0 MiB idle VRAM; wakes on /v1/audio/ap-bwe or engine=ap_bwe, unloads after %ds idle)\n",
                         lazy_idle_s);
        } else {
            std::lock_guard<std::mutex> lk(state.synth_mu);
            if (!state.ensure_ap_bwe_loaded_locked(&err)) {
                std::fprintf(stderr, "Failed to load AP-BWE (Engine #23): %s\n", err.c_str());
                return EXIT_FAILURE;
            }
        }
    }
    if (want_srota) {
        const bool sr_gpu = state.use_gpu_for_srota_turn();
        llama_voice::SrotaTurnLoadOptions sopts_st;
        sopts_st.use_vulkan     = sr_gpu;
        sopts_st.gpu_device     = lopts.gpu_device;
        sopts_st.cpu_threads    = lopts.cpu_threads;
        sopts_st.shared_backend = sr_gpu ? state.shared_gpu_backend() : nullptr;
        if (!state.srota_turn.load(srota_turn_path, sopts_st, &err)) {
            std::fprintf(stderr, "Failed to load Srota-Turn (Engine #16): %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (sr_gpu) state.srota_turn.set_shared_allocr(state.shared_gpu_allocr());
        std::vector<float> z(16640, 0.0f);
        (void) state.srota_turn.infer_stereo(z, z);
        std::fprintf(stderr, "[Server] Loaded Engine #16 Srota-Turn (%s, %.1f MiB, mode=%s)\n",
                     state.srota_turn.backend_name().c_str(), state.srota_turn.weight_bytes() / (1024.0 * 1024.0),
                     srota_turn_va_hint ? "va_hint" : "stereo");
    }
    if (want_diar) {
        const bool dr_gpu = state.use_gpu_for_diarizer();
        llama_voice::NemotronDiarLoadOptions dopts;
        dopts.use_vulkan     = dr_gpu;
        dopts.gpu_device     = lopts.gpu_device;
        dopts.cpu_threads    = lopts.cpu_threads;
        dopts.shared_backend = dr_gpu ? state.shared_gpu_backend() : nullptr;
        if (!state.diarizer.load(diarizer_path, dopts, &err)) {
            std::fprintf(stderr, "Failed to load Nemotron-3-Diarization (Engine #18): %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        if (dr_gpu) state.diarizer.set_shared_allocr(state.shared_gpu_allocr());
        std::vector<float> z(16000, 0.0f);
        (void) state.diarizer.diarize_offline(z);
        std::fprintf(stderr, "[Server] Loaded Engine #18 Nemotron-3-Diarization (%s, %.1f MiB, preset=%s)\n",
                     state.diarizer.backend_name().c_str(), state.diarizer.weight_bytes() / (1024.0 * 1024.0),
                     diarizer_preset.c_str());
    }
    if (want_vox) {
        llama_voice::VoxLockLoadOptions vopts;
        vopts.cpu_threads = lopts.cpu_threads;
        if (!state.voxlock.load(voxlock_path, vopts, &err)) {
            std::fprintf(stderr, "Failed to load VoxLock (Engine #19): %s\n", err.c_str());
            return EXIT_FAILURE;
        }
        for (const auto & kv : voxlock_targets) {
            std::vector<float> ra;
            uint32_t rsr = 0;
            if (llama_voice::io::read_audio_file(kv.second, ra, rsr) && !ra.empty()) {
                auto enr = state.voxlock.enroll(ra, static_cast<int>(rsr), kv.first);
                if (enr.valid()) {
                    std::fprintf(stderr, "[Server] VoxLock enrolled target '%s' from %s (%.1f ms)\n",
                                 kv.first.c_str(), kv.second.c_str(), enr.enroll_ms);
                    state.voxlock_enrollments[kv.first] = std::move(enr);
                }
            } else {
                std::fprintf(stderr, "Warning: failed to read --voxlock-target %s (%s)\n", kv.first.c_str(), kv.second.c_str());
            }
        }
        std::fprintf(stderr, "[Server] Loaded Engine #19 VoxLock (%s/%s, %.1f MiB, 0 MiB VRAM, %zu target(s), wake_voxlock=%s)\n",
                     state.voxlock.backend_name().c_str(), state.voxlock.config().quant.c_str(),
                     state.voxlock.weight_bytes() / (1024.0 * 1024.0), state.voxlock_enrollments.size(),
                     state.wake_voxlock_mode.c_str());
    }
    const auto t_ready = std::chrono::steady_clock::now();
    // Release freed glibc brk() shader-compile and GGUF staging arenas immediately back to the OS!
    llama_voice::platform::trim_heap();

    const double load_ms = std::chrono::duration<double, std::milli>(t_warm0 - t_load0).count();
    const double warm_ms = std::chrono::duration<double, std::milli>(t_ready - t_warm0).count();
    state.load_seconds   = std::round(load_ms) / 1000.0;
    const std::string bname = want_reverb ? state.pipeline.acoustic_model().backend_name()
                                          : (want_stt ? (state.stt_is_cohere ? state.cohere_stt.backend_name()
                                                                             : (state.stt_is_whisper ? state.whisper_stt.backend_name() : state.stt.backend_name()))
                                                      : (want_omni ? state.omni.backend_name() : "CPU"));
    const size_t total_voices = state.voices.size() + (want_kale ? state.kale.voices().size() : 0) + state.kokoro_voices_cache.size();
    std::fprintf(stderr,
        "llama-voice-server ready (backend=%s, reverb=%d, kale=%d, kokoro=%d%s, stt=%d, isolator=%d, vad=%d, speakers=%zu, omni=%d, wake=%d, load=%.0fms, warmup=%.0fms, voices=%zu, default=%s, rss=%.1fMB, peak_rss=%.1fMB)\n",
        bname.c_str(), want_reverb ? 1 : 0, want_kale ? 1 : 0, want_kokoro ? 1 : 0, state.kokoro_lazy ? "(lazy)" : "",
        want_stt ? 1 : 0, state.has_isolator() ? 1 : 0,
        state.has_vad() ? 1 : 0, state.speaker_id.gallery_size(), want_omni ? 1 : 0, want_wake ? 1 : 0,
        load_ms, warm_ms, total_voices, state.default_voice.c_str(), cur_rss_mb(), max_rss_mb());

    if (wyoming_binds.empty() && wyoming_port > 0) {
        wyoming_binds.push_back({"all", wyoming_host, wyoming_port, kWyoAll});
    } else if (!wyoming_binds.empty() && wyoming_port_set && wyoming_port > 0) {
        wyoming_binds.push_back({"all", wyoming_host, wyoming_port, kWyoAll});
    }

    SocketHandle http_fd = (http_port > 0) ? create_listen_socket(http_host, http_port) : kInvalidSocket;
    if (http_port > 0 && http_fd == kInvalidSocket) {
        std::fprintf(stderr, "Failed to bind HTTP on %s:%d\n", http_host.c_str(), http_port);
        return EXIT_FAILURE;
    }

    struct BoundWyoming {
        WyomingBindSpec spec;
        SocketHandle    fd = kInvalidSocket;
    };
    std::vector<BoundWyoming> wyo_socks;
    for (const auto & bs : wyoming_binds) {
        SocketHandle sfd = create_listen_socket(bs.host, bs.port);
        if (sfd == kInvalidSocket) {
            std::fprintf(stderr, "Failed to bind Wyoming (%s) on %s:%d\n", bs.role_name.c_str(), bs.host.c_str(), bs.port);
            if (http_fd != kInvalidSocket) close_socket(http_fd);
            for (const auto & bw : wyo_socks) close_socket(bw.fd);
            return EXIT_FAILURE;
        }
        wyo_socks.push_back({bs, sfd});
    }

    std::vector<std::thread> listeners;
    if (http_fd != kInvalidSocket) {
        std::fprintf(stderr, "  Web Voice Console: http://%s:%d/  (OpenAI HTTP + WS ws://%s:%d/v1/realtime)\n",
                     http_host.c_str(), http_port, http_host.c_str(), http_port);
        listeners.emplace_back([&]() {
            while (!g_stop.load()) {
                SocketHandle cfd = ::accept(http_fd, nullptr, nullptr);
                if (cfd != kInvalidSocket) {
                    std::thread(handle_http_client, cfd, std::ref(state)).detach();
                }
            }
        });
    }
    for (const auto & bw : wyo_socks) {
        std::fprintf(stderr, "  Wyoming TCP [%s] listening on tcp://%s:%d\n",
                     bw.spec.role_name.c_str(), bw.spec.host.c_str(), bw.spec.port);
        const SocketHandle lfd = bw.fd;
        const uint32_t rmask   = bw.spec.mask;
        listeners.emplace_back([&state, lfd, rmask]() {
            while (!g_stop.load()) {
                SocketHandle cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd != kInvalidSocket) {
                    std::thread(handle_wyoming_client, cfd, std::ref(state), rmask).detach();
                }
            }
        });
    }

    if (state.gpu_keepalive_enabled && state.gpu_backend != nullptr) {
        std::fprintf(stderr, "[Server] Active-turn GPU keep-alive enabled (80 ms pulse during active turns, 0%% idle)\n");
        listeners.emplace_back([&]() {
            while (!g_stop.load()) {
                const bool active = ServerState::now_ms() < state.active_turn_until_ms.load(std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(active ? 80 : 250));
                if (active) state.maybe_pulse_gpu_keepalive();
            }
        });
    }
    if (idle_sleep_s > 0 || (state.reverb_lazy && state.lazy_idle_s > 0) || (state.kokoro_lazy && state.lazy_idle_s > 0) || (state.qwen3_tts_lazy && state.lazy_idle_s > 0) || (state.breeze_tts_lazy && state.lazy_idle_s > 0)) {
        listeners.emplace_back([&]() {
            while (!g_stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                state.maybe_sleep_if_idle();
            }
        });
    }
    for (auto & th : listeners) {
        if (th.joinable()) th.join();
    }
    if (http_fd != kInvalidSocket) close_socket(http_fd);
    for (const auto & bw : wyo_socks) close_socket(bw.fd);
    std::fprintf(stderr, "llama-voice-server stopped cleanly.\n");
    return EXIT_SUCCESS;
}
